"""Fit the trainer's servo and battery model to recordings from your own duck.

On the Pi, runtime/diagnose/servo_record.py moves one joint at a time with the
duck held by its body, and logs each servo's goal, angle, load (PWM duty),
supply voltage and motor current. This replays those goals in the sim, on the
same hanging duck, and searches for the servo constants (torque constant,
winding resistance, firmware gain, friction, how friction grows with load,
rotor inertia, command delay) that make the sim's angles, duty and current
match the recording. The pack's resistance comes from how far the measured
voltage dips as the measured current rises.

    uv run python -m duckmac.servofit ~/duck-policies/servos_20270101_101500.json
    uv run python -m duckmac.servofit servos_*.json squat_*.json --out ~/duck-policies/servo_params.json

It prints how far the sim is from the recording with three servo models: the
Playground's (what every policy so far trained on), the published STS3215 fit
(BAM) and the fit to your duck; and writes servo_params.json. Train with it:

    uv run python -m duckmac.train --env getup --run getup_real1 --real-servos \\
        --set servo.params=~/duck-policies/servo_params.json

    uv run python -m duckmac.servofit --selftest    # no robot: a pretend duck with known servos
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from mujoco.batch import Batch

from . import sim
from .config import Config
from .servo import ServoModel, ServoParams, default_servo_config

GRID = 0.002  # s, goals and voltage are resampled to the physics step
SUBSTEPS = 2  # physics steps per servo refresh in the fit (4 ms)
MAX_SPEED = 5.24  # rad/s, firmware limit on its inner target (base env: max_motor_velocity)
# What is searched: name, lowest and highest multiple of the starting value
SEARCH = (
    ("kt", 0.5, 2.0),
    ("R", 0.5, 2.0),
    ("error_gain_ratio", 0.4, 2.5),
    ("friction_base", 0.25, 4.0),
    ("load_friction", 0.1, 4.0),
    ("friction_viscous", 0.1, 6.0),
    ("armature", 0.4, 2.5),
)
MAX_DELAY = 0.04  # s
MIN_AMPS_RANGE = 2.0  # A of battery current swing needed to trust the pack resistance
W_DUTY, W_AMPS = 0.10, 0.03  # rad of angle error that one unit of duty / one amp of error counts as

# The Playground's fixed servo, written as servo constants at a fixed 7.4 V
PLAYGROUND = ServoParams(kt=1.1776, R=2.4787, error_gain=0.166, error_gain_ratio=0.9161, max_pwm=0.9187,
                         armature=0.027, friction_base=0.068, load_friction=0.0, friction_viscous=0.0005)


class Segment:
    """One test move: goals for every servo and what the tested servo did."""

    def __init__(self, seg: dict, rec: dict, names: list[str]) -> None:
        rows = np.array(seg["rows"], float)  # t, id, goal, angle, speed, duty, volts, temp, amps
        ids = rec["servo_ids"]
        self.joint = seg["joints"][0]
        self.j = names.index(self.joint)
        self.bus_wait = 0.0
        if "goals" in seg:  # recorder version 2: goals logged as they were written
            goals = np.array(seg["goals"], float).reshape(-1, 3)
        else:
            # Version 1 stamped a row when its read returned, and each bus call
            # waited out the serial timeout (about 20 ms): the reading is one
            # call older than its stamp, the goal two.
            mine = np.where(rows[:-1, 1] == ids[self.joint])[0]
            wait = float(np.median(rows[mine + 1, 0] - rows[mine, 0])) if len(mine) else 0.0
            self.bus_wait = wait if wait > 0.008 else 0.0
            ok = np.isfinite(rows[:, 2])
            goals = np.stack([rows[ok, 0] - 2 * self.bus_wait, rows[ok, 1], rows[ok, 2]], axis=1)
            rows = rows.copy()
            rows[:, 0] = np.maximum(rows[:, 0] - self.bus_wait, 0.0)
        self.T = int(np.ceil(rows[:, 0].max() / GRID)) + 1
        t = np.arange(self.T) * GRID
        hold = rec.get("hold", rec["home"])
        self.goal = np.zeros((self.T, len(names)))
        self.start = np.zeros(len(names))
        for i, n in enumerate(names):
            r = rows[rows[:, 1] == ids[n]]
            g = goals[goals[:, 1] == ids[n]]
            self.start[i] = r[0, 3] if len(r) else hold.get(n, 0.0)
            if len(g) == 0:
                last = r[np.isfinite(r[:, 2]), 2] if len(r) else []
                self.goal[:, i] = last[0] if len(last) else hold.get(n, self.start[i])
                continue
            # zero-order hold: a goal stands until the next one is written
            k = np.clip(np.searchsorted(g[:, 0], t, side="right") - 1, 0, len(g) - 1)
            self.goal[:, i] = g[k, 2]
        m = rows[rows[:, 1] == ids[self.joint]]
        self.volts = np.interp(t, m[:, 0], m[:, 6])  # the supply at the tested servo
        self.t = m[:, 0]
        self.k = np.clip(np.round(m[:, 0] / (GRID * SUBSTEPS)).astype(int), 0, None)
        self.angle, self.duty, self.amps = m[:, 3], m[:, 5], np.abs(m[:, 8])
        err = m[:, 2] - m[:, 3]
        ok = np.abs(err) > 0.02
        # servos differ in which way round they report load: line it up with (goal - angle)
        self.duty_sign = -1.0 if ok.sum() > 5 and np.sum(self.duty[ok] * err[ok]) < 0 else 1.0
        self.duty = self.duty * self.duty_sign
        self.rows = rows


def battery_fit(recs: list[dict]) -> dict:
    """Pack + wiring resistance: the slope of supply voltage against total battery current."""
    amps_all, volts_all = [], []
    for rec in recs:
        for seg in rec["segments"]:
            rows = np.array(seg["rows"], float)
            if len(rows) < 50:
                continue
            t = np.arange(0.0, rows[:, 0].max(), 0.02)
            total = np.zeros(len(t))
            for sid in np.unique(rows[:, 1]):
                r = rows[rows[:, 1] == sid]
                total += np.interp(t, r[:, 0], np.abs(r[:, 5] * r[:, 8]))  # duty x motor amps
            volts = np.interp(t, rows[:, 0], rows[:, 6])
            # the voltage reading has 0.1 V steps: average over half-second blocks
            n = len(t) // 25
            if n:
                amps_all.append(total[: n * 25].reshape(n, 25).mean(1))
                volts_all.append(volts[: n * 25].reshape(n, 25).mean(1) - volts.max())
    if not amps_all:
        return {"ohms": 0.0, "amps_range": 0.0, "points": 0}
    amps, volts = np.concatenate(amps_all), np.concatenate(volts_all)
    span = float(np.percentile(amps, 98) - np.percentile(amps, 2))
    out = {"ohms": 0.0, "amps_range": span, "points": int(len(amps)), "peak_amps": float(amps.max())}
    if span >= 0.3:
        out["rough_ohms"] = float(max(0.0, -np.polyfit(amps, volts, 1)[0]))
    if span >= MIN_AMPS_RANGE:  # enough load to trust it in training
        out["ohms"] = out["rough_ohms"]
    return out


class Replay:
    """Replays every segment with many candidate servos at once (one sim per pair)."""

    def __init__(self, segments: list[Segment], candidates: int, playground=None, firmware_kp: float = 32.0,
                 nthread: int = 0) -> None:
        self.segs, self.P, self.S = segments, candidates, len(segments)
        self.kp = firmware_kp
        self.model = sim.build_hanging_spec(sim.find_playground(playground)).compile()
        self.model.opt.timestep = GRID
        m = self.model
        self.names = [m.actuator(i).name for i in range(m.nu)]
        jid = [m.joint(n).id for n in self.names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dofs = np.array([m.jnt_dofadr[j] for j in jid])
        all_names = {m.joint(j).name for j in range(m.njnt)}
        self.backlash = np.array([m.joint(n + "_backlash").qposadr[0] if n + "_backlash" in all_names else -1
                                  for n in self.names])
        self.n = self.P * self.S
        self.batch = Batch(m, self.n, nthread=nthread)
        cfg = Config.make(default_servo_config())
        cfg.battery_ohms = [0.0, 0.0]
        cfg.battery_ohms_from_fit = False
        cfg.idle_amps = 0.0
        cfg.volt_lag = 1e-6  # the supply is the recorded one, not a model
        self.servo = ServoModel(self.batch, m, self.dofs, cfg, np.random.default_rng(0))
        self.qpos, self.qvel, self.ctrl = (self.batch.bind(k) for k in ("qpos", "qvel", "ctrl"))
        self.seg_of = np.tile(np.arange(self.S), self.P)  # sim -> segment
        self.cand_of = np.repeat(np.arange(self.P), self.S)  # sim -> candidate
        self.joint_of = np.array([s.j for s in segments])[self.seg_of]
        self.T = max(s.T for s in segments)
        pad = lambda a, T: np.concatenate([a, np.repeat(a[-1:], T - len(a), 0)])  # noqa: E731
        self.goal = np.stack([pad(s.goal, self.T) for s in segments])  # (S, T, nu)
        self.volts = np.stack([pad(s.volts, self.T) for s in segments])  # (S, T)
        self.start = np.stack([s.start for s in segments])

    def run(self, servos: list[ServoParams], delays: np.ndarray, fixed_volts: float | None = None):
        """Returns per candidate the loss and its parts (angle, duty, amps mean abs errors)."""
        assert len(servos) == self.P
        ids = np.arange(self.n)
        sv = self.servo
        for c, p in enumerate(servos):
            mine = ids[self.cand_of == c]
            sv.set_servo(mine, p, self.kp)
            sv.stall_per_volt[mine] = p.max_pwm * p.kt / p.R
        self.batch.set_const(ids)
        self.batch.reset(ids)
        q0 = np.zeros((self.n, self.model.nq))
        q0[:, self.qadr] = self.start[self.seg_of]
        self.qpos[:] = q0
        self.qvel[:] = 0.0
        v0 = self.volts[self.seg_of, 0] if fixed_volts is None else np.full(self.n, fixed_volts)
        sv.battery_volts[:] = v0
        sv.reset(ids)
        self.batch.forward(ids)
        shift = np.round(np.asarray(delays)[self.cand_of] / GRID).astype(int)
        inner = self.start[self.seg_of].copy()
        steps = self.T // SUBSTEPS
        rows = np.arange(self.n)
        angle = np.zeros((steps, self.n))
        duty = np.zeros((steps, self.n))
        amps = np.zeros((steps, self.n))
        has = self.backlash >= 0
        for k in range(steps):
            g = np.clip(k * SUBSTEPS - shift, 0, self.T - 1)
            goal = self.goal[self.seg_of, g]
            lim = MAX_SPEED * GRID * SUBSTEPS
            inner = np.clip(goal, inner - lim, inner + lim)
            self.ctrl[:] = inner
            if fixed_volts is None:
                sv.battery_volts[:] = self.volts[self.seg_of, min(k * SUBSTEPS, self.T - 1)]
            self.batch.step(nstep=SUBSTEPS)
            sv.update(GRID * SUBSTEPS)
            q = self.qpos[:, self.qadr].copy()
            q[:, has] += self.qpos[:, self.backlash[has]]
            angle[k] = q[rows, self.joint_of]
            duty[k] = sv.duty[rows, self.joint_of]
            amps[k] = np.abs(sv.amps[rows, self.joint_of])
        parts = np.zeros((self.P, self.S, 3))
        for s, seg in enumerate(self.segs):
            k = np.minimum(seg.k, steps - 1)
            for c in range(self.P):
                i = c * self.S + s
                parts[c, s] = (
                    np.abs(angle[k, i] - seg.angle).mean(),
                    np.abs(duty[k, i] - seg.duty).mean(),
                    np.abs(amps[k, i] - seg.amps).mean(),
                )
        e = parts.mean(1)
        loss = e[:, 0] + W_DUTY * e[:, 1] + W_AMPS * e[:, 2]
        return loss, e, parts


def fit(segments: list[Segment], start: ServoParams, iters: int = 20, pop: int = 24, seed: int = 0,
        playground=None, firmware_kp: float = 32.0, log=print):
    """Cross-entropy search over the SEARCH multipliers and the command delay."""
    rng = np.random.default_rng(seed)
    rp = Replay(segments, pop, playground, firmware_kp)
    lo = np.log([s[1] for s in SEARCH])
    hi = np.log([s[2] for s in SEARCH])
    mean = np.zeros(len(SEARCH))
    sigma = np.full(len(SEARCH), 0.3)
    d_mean, d_sigma = 0.008, 0.008
    base = np.array([getattr(start, s[0]) for s in SEARCH])
    base = np.where(base > 0, base, 0.05)  # e.g. a start without load friction

    def make(x):
        return replace(start, **{s[0]: float(base[i] * np.exp(x[i])) for i, s in enumerate(SEARCH)})

    best = (np.inf, None, None, None)
    elite = max(4, pop // 4)
    for it in range(iters):
        X = np.clip(mean + sigma * rng.standard_normal((pop, len(SEARCH))), lo, hi)
        D = np.clip(d_mean + d_sigma * rng.standard_normal(pop), 0.0, MAX_DELAY)
        X[0], D[0] = mean, d_mean
        if best[1] is not None:
            X[1], D[1] = best[1], best[2]
        loss, e, _ = rp.run([make(x) for x in X], D)
        order = np.argsort(loss)
        if loss[order[0]] < best[0]:
            best = (float(loss[order[0]]), X[order[0]].copy(), float(D[order[0]]), e[order[0]].copy())
        top = order[:elite]
        mean = X[top].mean(0)
        sigma = np.maximum(X[top].std(0), 0.01)
        d_mean, d_sigma = float(D[top].mean()), max(float(D[top].std()), 0.0005)
        log(f"  search {it + 1:2d}/{iters}: angle error {best[3][0] * 57.3:.2f} deg, "
            f"duty {best[3][1] * 100:.1f}%, current {best[3][2]:.2f} A")
    return make(best[1]), best[2], rp


def compare(rp: Replay, servos: dict[str, tuple[ServoParams, float, float | None]]):
    """Errors of named servo models (params, delay, fixed volts or None) on every segment."""
    out = {}
    for name, (p, delay, volts) in servos.items():
        _, e, parts = rp.run([p] * rp.P, np.full(rp.P, delay), fixed_volts=volts)
        out[name] = (e[0], parts[0])
    return out


def load_recordings(paths: list[str]) -> list[dict]:
    recs = []
    for path in paths:
        rec = json.loads(Path(path).expanduser().read_text())
        if "segments" not in rec:
            print(f"{path}: no test moves in it (a --registers file?), skipped")
            continue
        recs.append(rec)
    return recs


def run_fit(recs: list[dict], out: Path, iters: int, pop: int, playground=None, firmware_kp: float | None = None,
            log=print) -> dict:
    model = sim.build_hanging_spec(sim.find_playground(playground)).compile()
    names = [model.actuator(i).name for i in range(model.nu)]
    segments = [Segment(seg, rec, names) for rec in recs for seg in rec["segments"]
                if seg["kind"] == "single" and len(seg["rows"]) > 100]
    if not segments:
        sys.exit("No single-joint test moves in these recordings: run servo_record.py without --squat first.")
    if firmware_kp is None:
        ps = {r.get("P") for rec in recs for r in rec.get("registers", {}).values()} - {None}
        firmware_kp = float(ps.pop()) if len(ps) == 1 else 32.0
        if len(ps) > 0:
            log(f"Servos have different P settings {sorted(ps | {firmware_kp})}: using {firmware_kp:.0f}.")
    secs = sum(s.T * GRID for s in segments)
    log(f"{len(segments)} test moves, {secs:.0f} s, firmware P {firmware_kp:.0f}. Searching ({iters} rounds of {pop}) ...")
    start = ServoParams()
    top_duty = max(float(np.abs(s.duty).max()) for s in segments)
    if top_duty > start.max_pwm + 0.015:  # these servos report (and so give) more duty than BAM's 0.97
        start = replace(start, max_pwm=min(1.0, top_duty))
    waits = [s.bus_wait for s in segments if s.bus_wait]
    if waits:
        log(f"Recorded with the first, slow recorder ({1 / (3 * np.mean(waits)):.0f} samples a second): "
            f"times shifted by its {np.mean(waits) * 1000:.0f} ms bus wait.")
    fitted, delay, rp = fit(segments, start, iters, pop, playground=playground, firmware_kp=firmware_kp, log=log)
    battery = battery_fit(recs)
    fitted = replace(fitted, battery_ohms=battery["ohms"])
    res = compare(rp, {
        "Playground servo (what policies trained on so far)": (PLAYGROUND, 0.0, 7.4),
        "Published STS3215 fit (BAM M3)": (start, 0.005, None),
        "Fit to this duck": (fitted, delay, None),
    })
    log("\nHow far the sim is from the recording (average over the test moves):")
    log(f"  {'servo model':52s} {'angle':>9s} {'duty':>7s} {'current':>8s}")
    for name, (e, _) in res.items():
        log(f"  {name:52s} {e[0] * 57.3:6.2f} deg {e[1] * 100:5.1f} % {e[2]:6.2f} A")
    log("\nPer joint, angle error in degrees (Playground / published / this duck):")
    rows = list(res.values())
    for s, seg in enumerate(segments):
        log(f"  {seg.joint:16s} " + " / ".join(f"{r[1][s, 0] * 57.3:5.2f}" for r in rows))
    log("\nServo constants (published fit -> this duck):")
    for k in [s[0] for s in SEARCH]:
        a, b = getattr(start, k), getattr(fitted, k)
        log(f"  {k:18s} {a:8.4f} -> {b:8.4f}  ({b / a:4.2f}x)")
    log(f"  command delay      {delay * 1000:.0f} ms")
    v = float(np.mean([s.volts.mean() for s in segments]))
    log(f"\nAt the recorded {v:.1f} V one servo stalls at {fitted.stall_torque(v):.2f} Nm drawing "
        f"{fitted.stall_amps(v):.1f} A, and spins at up to {fitted.no_load_speed(v):.1f} rad/s unloaded.")
    if battery["ohms"] > 0:
        log(f"Battery and wiring: {battery['ohms']:.2f} ohm (current went up to {battery['peak_amps']:.1f} A). "
            f"At 10 A that is a {battery['ohms'] * 10:.1f} V drop.")
    else:
        rough = f" (a rough reading: {battery['rough_ohms']:.2f} ohm)" if "rough_ohms" in battery else ""
        log(f"Battery: the current only varied by {battery['amps_range']:.1f} A, too little to measure the pack's "
            f"resistance{rough}. Training keeps its wide range (servo.battery_ohms). For a real figure record "
            "servo_record.py --squat and pass that file here as well.")
    result = {
        "servo": asdict(fitted),
        "command_delay": delay,
        "firmware_kp": firmware_kp,
        "battery": battery,
        "errors": {name: {"angle_deg": float(e[0] * 57.3), "duty": float(e[1]), "amps": float(e[2])}
                   for name, (e, _) in res.items()},
        "recordings": [r.get("time", "") for r in recs],
    }
    out.write_text(json.dumps(result, indent=2))
    log(f"\nSaved {out}\nTrain with it:  --real-servos --set servo.params={out}")
    return result


def selftest(playground=None, iters: int = 30, pop: int = 32, joints=None) -> dict:
    """Record a pretend duck whose servos are known, with the real recorder, and fit it."""
    import importlib.util
    import tempfile

    from .fakeduck import FakeBus

    path = Path(__file__).resolve().parents[3] / "runtime" / "diagnose" / "servo_record.py"
    spec = importlib.util.spec_from_file_location("servo_record", path)
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    true = replace(ServoParams(), kt=1.10, R=2.9, error_gain_ratio=1.0, friction_base=0.08, load_friction=0.32,
                   friction_viscous=0.05, armature=0.02)
    ids = {n: v[0] for n, v in sr.JOINTS.items()}
    bus = FakeBus(ids, true, battery_volts=7.9, battery_ohms=0.25, playground=playground)
    offsets = {n: 0.0 for n in sr.JOINTS}
    limits = {n: [v[2], v[3]] for n, v in sr.JOINTS.items()}
    rec = sr.Recorder(bus, offsets, limits, now=bus.now, sleep=bus.sleep)
    joints = joints or ["left_hip_pitch", "left_knee", "left_ankle", "right_hip_roll", "right_knee"]
    print(f"Pretend duck: recording {len(joints)} joints with runtime/diagnose/servo_record.py ...")
    segments, hold = sr.record(rec, joints, log=lambda *_: None)
    squat, _ = sr.record(rec, sr.LEGS, squat=True, log=lambda *_: None)  # in the air: only checks the path
    segments += squat
    out = {"version": 1, "time": "selftest", "offsets": offsets, "limits": limits, "servo_ids": ids,
           "home": {n: v[1] for n, v in sr.JOINTS.items()}, "hold": hold, "segments": segments,
           "registers": {n: {"P": 32} for n in sr.JOINTS}}
    n_rows = sum(len(s["rows"]) for s in segments)
    print(f"{n_rows} samples.")
    out = json.loads(json.dumps(out))  # as it would come from the file
    with tempfile.TemporaryDirectory() as tmp:
        result = run_fit([out], Path(tmp) / "servo_params.json", iters, pop, playground)
    print("\nThe pretend duck's real constants, and the fit:")
    for k in [s[0] for s in SEARCH]:
        print(f"  {k:18s} true {getattr(true, k):7.4f}   fit {result['servo'][k]:7.4f}")
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", nargs="*", help="servo_record.py .json files (test moves, and --squat ones)")
    p.add_argument("--out", help="where to write the fit (default: servo_params.json next to the first recording)")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--pop", type=int, default=32)
    p.add_argument("--firmware-kp", type=float, help="the servos' P setting (default: as recorded, else 32)")
    p.add_argument("--playground")
    p.add_argument("--selftest", action="store_true", help="no robot: record and fit a pretend duck")
    a = p.parse_args(argv)
    if a.selftest:
        selftest(a.playground)
        return
    if not a.recordings:
        p.error("give at least one recording (or --selftest)")
    recs = load_recordings(a.recordings)
    if not recs:
        sys.exit("Nothing to fit.")
    out = Path(a.out).expanduser() if a.out else Path(a.recordings[0]).expanduser().with_name("servo_params.json")
    run_fit(recs, out, a.iters, a.pop, a.playground, a.firmware_kp)


if __name__ == "__main__":
    main()
