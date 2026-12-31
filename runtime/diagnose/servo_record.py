"""Record how the duck's servos really behave, to make the training sim match them.

Each STS3215 reports more than its position: speed, "load" (the PWM duty its
firmware is driving the motor with), supply voltage, temperature and motor
current. This script moves one joint at a time through a fixed set of test
moves and logs all of that, plus what the other servos draw, so that
`python -m duckmac.servofit` on the Mac can fit the trainer's servo and
battery model to this duck.

    # 1. the settings stored in each servo (no movement, torque untouched)
    python ~/rl-duck/runtime/diagnose/servo_record.py --registers

    # 2. the test moves: duck on its stand (or held by the body) with BOTH LEGS
    #    HANGING FREE, clear of the bench. About 15 s per joint, 2.5 min for the legs.
    python ~/rl-duck/runtime/diagnose/servo_record.py

    # optional: the head as well, or only some joints
    python ~/rl-duck/runtime/diagnose/servo_record.py --head
    python ~/rl-duck/runtime/diagnose/servo_record.py --joints left_knee right_knee

    # optional, on the floor with a hand ready to catch it: slow stand-up /
    # crouch moves on both legs. Shows how far the battery sags under real load.
    python ~/rl-duck/runtime/diagnose/servo_record.py --squat

Stop skills.py (or anything else using the servos) first. Ctrl+C at any time
makes every servo go limp. The run also stops by itself, limp, if a servo
pushes at over 90% for a second (something is blocking it) or the supply drops
under 5.5 V. Recordings go in ~/servo_recordings/ as .json; copy them to the Mac.

Joint angles use the offsets in ~/duck_config.json, as the runtime does, and
the limits in ~/duck_joint_limits.json if the calibration page has saved any.
"""

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "calibrate"))

# name: (servo id, home angle, model range lo, hi, test amplitude) in radians.
# Home is the walk's standing pose (init_pos in v2_rl_walk_mujoco.py).
JOINTS = {
    "left_hip_yaw": (20, 0.002, -0.52, 0.52, 0.30),
    "left_hip_roll": (21, 0.053, -0.44, 0.44, 0.20),
    "left_hip_pitch": (22, -0.63, -1.22, 0.52, 0.35),
    "left_knee": (23, 1.368, -1.57, 1.57, 0.35),
    "left_ankle": (24, -0.784, -1.57, 1.57, 0.35),
    "neck_pitch": (30, 0.0, -0.35, 1.13, 0.25),
    "head_pitch": (31, 0.0, -0.78, 0.78, 0.30),
    "head_yaw": (32, 0.0, -2.79, 2.79, 0.50),
    "head_roll": (33, 0.0, -0.52, 0.52, 0.25),
    "right_hip_yaw": (10, -0.003, -0.52, 0.52, 0.30),
    "right_hip_roll": (11, -0.065, -0.44, 0.44, 0.20),
    "right_hip_pitch": (12, 0.635, -0.52, 1.22, 0.35),
    "right_knee": (13, 1.379, -1.57, 1.57, 0.35),
    "right_ankle": (14, -0.796, -1.57, 1.57, 0.35),
}
LEGS = [n for n in JOINTS if n.startswith(("left_", "right_"))]
HEAD = [n for n in JOINTS if n not in LEGS]

STEPS_PER_RAD = 4096 / (2 * math.pi)
AMPS_PER_UNIT = 0.0065
# Settings worth knowing for the sim: name: (address, bytes)
REGISTERS = {
    "firmware_main": (0, 1), "firmware_sub": (1, 1), "servo_main": (3, 1), "servo_sub": (4, 1),
    "return_delay": (7, 1), "min_angle": (9, 2), "max_angle": (11, 2), "max_temperature": (13, 1),
    "max_voltage": (14, 1), "min_voltage": (15, 1), "max_torque": (16, 2), "phase": (18, 1),
    "unloading_condition": (19, 1), "P": (21, 1), "D": (22, 1), "I": (23, 1),
    "min_start_force": (24, 2), "dead_zone_cw": (26, 1), "dead_zone_ccw": (27, 1),
    "protection_current": (28, 2), "angular_resolution": (30, 1), "position_offset": (31, 2),
    "mode": (33, 1), "protective_torque": (34, 1), "protection_time": (35, 1),
    "overload_torque": (36, 1), "speed_P": (37, 1), "overcurrent_time": (38, 1), "speed_I": (39, 1),
    "acceleration": (41, 1), "goal_speed": (46, 2), "torque_limit": (48, 2),
    "max_acceleration": (85, 1), "acceleration_multiplier": (86, 1),
}
MAX_LOAD_PCT = 90.0  # stop if a servo pushes this hard ...
MAX_LOAD_S = 1.0  # ... for this long
MIN_VOLTS = 5.5


def signmag(v, bit=15):
    mag = v & ((1 << bit) - 1)
    return -mag if v & (1 << bit) else mag


class Stop(Exception):
    pass


class FastIO:
    """Quick packets on a FeetechBus's serial port: a servo answers within about 1 ms.

    FeetechBus waits for an echo of what it sent, which this adapter doesn't
    give, so each of its calls lasts the full 20 ms serial timeout (16 samples a
    second). This asks for exactly the reply's length, and only reads on if what
    came back is an echo.
    """

    def __init__(self, bus):
        self.ser, self.lock = bus.ser, bus.lock

    def txrx(self, sid, instr, params, expect):
        body = bytes([sid, len(params) + 2, instr]) + bytes(params)
        pkt = b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])
        want = 6 + expect
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(pkt)
            buf = self.ser.read(want)
            n = min(len(buf), len(pkt))
            if n >= 4 and buf[:n] == pkt[:n]:  # an echoing adapter: skip the echo
                buf += self.ser.read(len(pkt))
                buf = buf[len(pkt):]
        if len(buf) < want or buf[:2] != b"\xff\xff" or buf[2] != sid or buf[3] != expect + 2:
            raise IOError(f"no or bad reply from servo {sid}")
        if ((~sum(buf[2:5 + expect])) & 0xFF) != buf[5 + expect]:
            raise IOError(f"checksum error from servo {sid}")
        return buf[5:5 + expect]

    def read(self, sid, addr, n, retries=0):
        return self.txrx(sid, 0x02, [addr, n], n)

    def write_u16(self, sid, addr, v):
        v = int(v)
        self.txrx(sid, 0x03, [addr, v & 0xFF, (v >> 8) & 0xFF], 0)


class Recorder:
    def __init__(self, bus, offsets, limits, now=time.monotonic, sleep=time.sleep, rate=100.0):
        self.bus, self.offsets, self.limits = bus, offsets, limits
        self.now, self.sleep, self.period = now, sleep, 1.0 / rate
        self.goal = {}  # joint: last goal written (rad)
        self.io = FastIO(bus) if hasattr(bus, "ser") else bus  # quick reads and goal writes
        self.t0 = None  # start of the move being recorded
        self.goal_log = None  # [t, servo id, goal] as each goal is written
        self.overload_since = {}
        self.missed = 0
        self.reads = 0

    # ------------------------------------------------------------- bus
    def read(self, name):
        """One servo's state: (angle rad, speed rad/s, duty -1..1, volts, temp C, amps) or None."""
        sid = JOINTS[name][0]
        self.reads += 1
        before = self.now()
        try:
            d = self.io.read(sid, 56, 15, retries=0)
        except Exception:
            self.missed += 1
            return None
        self.read_time = (before + self.now()) / 2
        pos = signmag(d[0] | d[1] << 8) / STEPS_PER_RAD - math.pi - self.offsets[name]
        speed = signmag(d[2] | d[3] << 8) / STEPS_PER_RAD
        duty = signmag(d[4] | d[5] << 8, 10) / 1000.0
        amps = signmag(d[13] | d[14] << 8) * AMPS_PER_UNIT
        return pos, speed, duty, d[6] / 10.0, d[7], amps

    def write_goal(self, name, q):
        lo, hi = self.limits[name]
        q = min(max(q, lo), hi)
        raw = int(round((q + self.offsets[name] + math.pi) * STEPS_PER_RAD))
        raw = min(max(raw, 0), 4095)
        before = self.now()
        try:
            self.io.write_u16(JOINTS[name][0], 42, raw)
            self.goal[name] = q
            if self.goal_log is not None:
                self.goal_log.append([round(before - self.t0, 4), JOINTS[name][0], round(q, 4)])
        except Exception:
            self.missed += 1

    def limp(self):
        try:
            self.bus.all_torque_off()
        except Exception:
            pass

    def registers(self, names):
        out = {}
        for n in names:
            sid, row = JOINTS[n][0], {}
            for key, (addr, size) in REGISTERS.items():
                try:
                    d = self.bus.read(sid, addr, size)
                    row[key] = d[0] | (d[1] << 8 if size == 2 else 0)
                except Exception:
                    row[key] = None
            out[n] = row
        return out

    # ------------------------------------------------------------ moves
    def check(self, name, sample, t):
        _, _, duty, volts, _, _ = sample
        if volts < MIN_VOLTS:
            raise Stop(f"supply dropped to {volts:.1f} V")
        if abs(duty) * 100 >= MAX_LOAD_PCT:
            since = self.overload_since.setdefault(name, t)
            if t - since > MAX_LOAD_S:
                raise Stop(f"{name} pushed at over {MAX_LOAD_PCT:.0f}% for {MAX_LOAD_S:.0f} s: is something blocking it?")
        else:
            self.overload_since.pop(name, None)

    def run(self, duration, goals, fast, slow, rows, goal_log=None):
        """Follow goals(t) -> {joint: rad}. Each cycle reads every joint in fast and one of slow.

        rows gets [t, servo id, goal, angle, speed, duty, volts, temp, amps], t being
        when the servo was asked; goal_log gets [t, servo id, goal] per goal written.
        """
        t0 = self.t0 = self.now()
        self.goal_log = goal_log
        k = 0
        while True:
            start = self.now()
            t = start - t0
            if t >= duration:
                break
            for name, q in goals(t).items():
                self.write_goal(name, q)
            reading = list(fast)
            if slow:
                reading.append(slow[k % len(slow)])
            for name in reading:
                s = self.read(name)
                if s is None:
                    continue
                ts = self.read_time - t0
                rows.append([round(ts, 4), JOINTS[name][0], round(self.goal.get(name, float("nan")), 4),
                             round(s[0], 4), round(s[1], 3), s[2], s[3], s[4], round(s[5], 4)])
                self.check(name, s, ts)
            k += 1
            left = self.period - (self.now() - start)
            if left > 0:
                self.sleep(left)

    def glide(self, targets, seconds, names):
        """Torque on, then move from where the joints are to targets, smoothly."""
        start = {}
        for n in names:
            s = None
            for _ in range(5):
                s = self.read(n)
                if s is not None:
                    break
            if s is None:
                raise Stop(f"{n} (servo {JOINTS[n][0]}) does not answer")
            start[n] = s[0]
        for n in names:
            sid = JOINTS[n][0]
            self.bus.write_u8(sid, 41, 0)  # no acceleration ramp, as the runtime
            self.bus.write_u16(sid, 46, 0)  # full speed
            self.bus.write_u16(sid, 48, 1000)  # full torque
            self.write_goal(n, start[n])
            self.bus.torque(sid, True)

        def goals(t):
            a = 0.5 - 0.5 * math.cos(math.pi * min(1.0, t / seconds))
            return {n: start[n] + a * (targets[n] - start[n]) for n in names}

        self.run(seconds + 0.3, goals, [], names, [])
        self.goal_log = None


def test_move(t, amp):
    """Offset from the centre at time t of the 15 s single-joint test."""
    if t < 1.0:
        return 0.0
    if t < 3.8:  # steps
        return amp * (1.0, -1.0, 0.5, 0.0)[int((t - 1.0) / 0.7)]
    if t < 9.8:  # sine sweep 0.4 -> 2.5 Hz
        u = t - 3.8
        return 0.6 * amp * math.sin(2 * math.pi * (0.4 * u + 0.5 * (2.1 / 6.0) * u * u))
    if t < 14.8:  # one slow cycle: friction and gravity
        return amp * math.sin(2 * math.pi * 0.2 * (t - 9.8))
    return 0.0


TEST_SECONDS = 15.0


def squat_move(t):
    """Leg-bend factor (1 = home crouch, 0.6 = nearly straight) at time t of the squat test."""
    if t < 1.0:
        return 1.0
    if t < 9.0:  # two slow cycles
        return 0.8 + 0.2 * math.cos(2 * math.pi * 0.25 * (t - 1.0))
    if t < 14.0:  # three quicker ones
        return 0.8 + 0.2 * math.cos(2 * math.pi * 0.6 * (t - 9.0))
    return 1.0


SQUAT_SECONDS = 15.0


def record(rec, joints, squat=False, log=print):
    """Run the tests; returns the list of segments."""
    home = {n: JOINTS[n][1] for n in JOINTS}
    centre, amp = {}, {}
    for n in joints:
        lo, hi = rec.limits[n]
        a = min(JOINTS[n][4], 0.45 * (hi - lo))
        centre[n] = min(max(home[n], lo + a), hi - a)
        amp[n] = a
    hold = dict(home)
    hold.update(centre)
    powered = LEGS if squat else sorted(set(joints) | set(LEGS if any(j in LEGS for j in joints) else []),
                                        key=list(JOINTS).index)
    segments = []
    try:
        log("Moving to the start pose ...")
        rec.glide({n: hold[n] for n in powered}, 2.5, powered)
        if squat:
            pitch = [n for n in LEGS if n.endswith(("hip_pitch", "knee", "ankle"))]
            log("Squat test: 15 s of slow then quicker stand-ups. Keep a hand ready.")
            rows, sent = [], []
            rec.run(SQUAT_SECONDS, lambda t: {n: home[n] * squat_move(t) for n in pitch}, LEGS, [], rows, sent)
            segments.append({"kind": "squat", "joints": pitch, "rows": rows, "goals": sent})
        else:
            for n in joints:
                others = [m for m in powered if m != n]
                log(f"{n} (servo {JOINTS[n][0]}): +-{math.degrees(amp[n]):.0f} deg around {math.degrees(centre[n]):.0f} deg")
                rows, sent = [], []
                rec.run(TEST_SECONDS, lambda t, n=n: {n: centre[n] + test_move(t, amp[n])}, [n], others, rows, sent)
                rec.goal_log = None
                rec.write_goal(n, centre[n])
                segments.append({"kind": "single", "joints": [n], "centre": centre[n], "amplitude": amp[n],
                                 "rows": rows, "goals": sent})
        log("Done: going limp in 2 s (support the duck).")
        rec.sleep(2.0)
    finally:
        rec.limp()
    return segments, hold


def load_json(path):
    try:
        with open(os.path.expanduser(path)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--registers", action="store_true", help="only read each servo's stored settings")
    p.add_argument("--head", action="store_true", help="test the four head servos as well")
    p.add_argument("--joints", nargs="+", choices=list(JOINTS), help="test only these joints")
    p.add_argument("--squat", action="store_true", help="floor test: slow stand-up / crouch on both legs")
    p.add_argument("--rate", type=float, default=100.0, help="samples per second to aim for")
    p.add_argument("--config", default="~/duck_config.json")
    p.add_argument("--limits", default="~/duck_joint_limits.json")
    p.add_argument("--out", default="~/servo_recordings")
    p.add_argument("--yes", action="store_true", help="don't ask before moving")
    a = p.parse_args(argv)

    from feetech import FeetechBus

    cfg = load_json(a.config)
    offsets = {n: float(cfg.get("joints_offsets", {}).get(n, 0.0)) for n in JOINTS}
    if not cfg.get("joints_offsets"):
        print(f"Note: no joints_offsets in {a.config}: using 0 for every joint.")
    saved = load_json(a.limits).get("joints", {})
    limits = {}
    for n, (_, _, lo, hi, _) in JOINTS.items():
        s = saved.get(n, {})
        limits[n] = [max(lo, s.get("min", lo)), min(hi, s.get("max", hi))]
    joints = a.joints or (LEGS + (HEAD if a.head else []))

    bus = FeetechBus(a.port)
    rec = Recorder(bus, offsets, limits, rate=a.rate)
    out = {"version": 2, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "offsets": offsets, "limits": limits,
           "servo_ids": {n: JOINTS[n][0] for n in JOINTS}, "home": {n: JOINTS[n][1] for n in JOINTS}}
    print("Reading the servos' settings ...")
    out["registers"] = rec.registers(list(JOINTS))
    print(f"{'joint':16s} {'id':>3s} {'P':>4s} {'D':>4s} {'I':>4s} {'accel':>5s} {'torque lim':>10s} "
          f"{'prot. current':>13s} {'overload %':>10s} {'firmware':>8s}")
    for n, r in out["registers"].items():
        def g(k):
            return "?" if r[k] is None else str(r[k])
        amps = "?" if r["protection_current"] is None else f"{r['protection_current'] * AMPS_PER_UNIT:.2f} A"
        print(f"{n:16s} {JOINTS[n][0]:3d} {g('P'):>4s} {g('D'):>4s} {g('I'):>4s} {g('acceleration'):>5s} "
              f"{g('torque_limit'):>10s} {amps:>13s} {g('overload_torque'):>10s} "
              f"{g('firmware_main') + '.' + g('firmware_sub'):>8s}")
    ps = {r["P"] for r in out["registers"].values()}
    if ps != {32}:
        print("Note: the walk was trained for P = 32 on every servo (skills.py / the walk script set it with -p 32).")

    folder = os.path.expanduser(a.out)
    os.makedirs(folder, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if a.registers:
        path = os.path.join(folder, f"registers_{stamp}.json")
    else:
        if a.squat:
            print("\nSQUAT TEST: duck standing on the floor in its usual crouch, a hand ready to catch it.")
        else:
            print("\nTEST MOVES: the duck must be held by its body with both legs hanging free,\n"
                  "nothing within reach of the feet" + (" or the head." if a.head else "."))
        if not a.yes and input("Servos will switch on and move. Ready? [y/N] ").strip().lower() != "y":
            sys.exit("Nothing moved.")
        try:
            segments, hold = record(rec, joints, squat=a.squat)
            out["status"] = "complete"
        except KeyboardInterrupt:
            rec.limp()
            sys.exit("Stopped: servos limp. Nothing saved.")
        except Stop as e:
            rec.limp()
            sys.exit(f"Stopped, servos limp: {e}. Nothing saved.")
        out["segments"], out["hold"] = segments, hold
        n_rows = sum(len(s["rows"]) for s in segments)
        secs = sum(s["rows"][-1][0] for s in segments if s["rows"])
        rate = n_rows / max(secs, 1e-9)
        print(f"{n_rows} samples, about {rate:.0f} per second; "
              f"{rec.missed} of {rec.reads} reads got no answer.")
        if rate < 80 and not a.squat:
            print("That is slower than expected (about 200 a second): tell Claude, the fit still works but is rougher.")
        path = os.path.join(folder, f"{'squat' if a.squat else 'servos'}_{stamp}.json")
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"Saved {path}")
    if not a.registers:
        print("Copy it to the Mac and fit the sim to it:\n"
              f"  scp kev@bdx01.local:{path} ~/duck-policies/\n"
              "  cd ~/rl-duck/training/mac && uv run python -m duckmac.servofit ~/duck-policies/" + os.path.basename(path))


if __name__ == "__main__":
    main()
