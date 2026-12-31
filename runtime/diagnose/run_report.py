"""Read a skills.py run log and say what the duck's stance and sway look like.

The skills app logs every control step to ~/duck_logs (see
runtime/skills/run_log.py). This reads one log and prints:

  * Loop timing: how long steps took, how stale the IMU sample was.
  * Stance: the body's lean (roll / pitch from the accelerometer) and, per
    joint, the home pose the policy was trained around, the goal sent, where
    the joint really was, how far it sagged short of its goal, and how
    differently the left and right legs stand.
  * Sway: the strongest side-to-side rocking frequency and size, whether it
    matches the gait clock, which joints swing with it, how far each joint
    lags its goal at that frequency, and what the foot switches did.
  * Hints: plain-language guesses at causes from the numbers above.

Use it on the Pi or copy the .bin and .json to a Mac:

    python ~/rl-duck/runtime/diagnose/run_report.py                 # newest log in ~/duck_logs
    python run_report.py ~/duck_logs/20261231-111500.bin --skill posture
    python run_report.py LOG --start 10 --end 40 --plot sway.png      # needs matplotlib
    python run_report.py --selftest                                   # made-up log, no duck

A good recording for the sway: start the app, leave it standing still in the
skill that sways (walk with the sticks centred, or posture) for 30 s, then
Ctrl-C. Do the same in the other skill, and say which one swayed.
"""

import argparse
import glob
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "skills"))
from run_log import JOINTS, SKILLS, load  # noqa: E402

LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
# Right leg joint = MIRROR x left leg joint for a mirror-image pose
# (from the home pose: hip yaw/roll/pitch change sign, knee/ankle don't).
MIRROR = np.array([-1, -1, -1, 1, 1])
LEG_NAMES = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"]
STILL_CMD = 0.01  # walk command norm below this = told to stand still
SWAY_BAND = (0.2, 6.0)  # Hz searched for the sway


def deg(x):
    return np.degrees(x)


def tilt(d):
    ax, ay, az = d["acc.x"], d["acc.y"], d["acc.z"]
    roll = np.degrees(np.arctan2(ay, az))
    pitch = np.degrees(np.arctan2(-ax, np.hypot(ay, az)))
    return roll, pitch


def stack(d, prefix):
    return np.stack([d[f"{prefix}.{n}"] for n in JOINTS], axis=1)


def spectrum(x, fs):
    x = np.asarray(x, float) - np.mean(x)
    if len(x) < 32:
        return np.array([]), np.array([])
    w = np.hanning(len(x))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    a = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
    return f, a


def at_freq(x, t, f):
    """Amplitude and phase (rad) of x at frequency f (least squares sine fit)."""
    x = np.asarray(x, float) - np.mean(x)
    c, s = np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)
    A = np.stack([c, s], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, x, rcond=None)
    return math.hypot(a, b), math.atan2(-b, a)


def lag_ms(sent, got, fs, max_lag=0.3):
    """Delay (ms) that best lines `got` up with `sent` (cross-correlation)."""
    a = np.asarray(sent, float) - np.mean(sent)
    b = np.asarray(got, float) - np.mean(got)
    if np.std(a) < 1e-4 or np.std(b) < 1e-4:
        return float("nan")
    n = int(max_lag * fs)
    best, best_k = -np.inf, 0
    for k in range(0, n + 1):
        c = np.dot(a[: len(a) - k], b[k:]) / (len(a) - k)
        if c > best:
            best, best_k = c, k
    return 1000.0 * best_k / fs


def longest_runs(mask, min_len):
    """[(start, end)] index ranges where mask is True for at least min_len rows."""
    out, start = [], None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def report(d, header, skill=None, start=None, end=None, plot=None):
    t = d["t"]
    fs = float(header.get("control_freq") or 50)
    home = np.asarray(header.get("home"), float)
    sel = np.ones(len(t), bool)
    if start is not None:
        sel &= t >= start
    if end is not None:
        sel &= t <= end
    skills = d["skill"].astype(int)
    if skill:
        sel &= skills == SKILLS.index(skill)
    if sel.sum() < 10:
        print("Not enough steps in the chosen part of the log.")
        return
    d = {k: v[sel] for k, v in d.items()}
    t, skills = d["t"], skills[sel]
    hints = []

    print(f"Log started {header.get('started')}, {len(t)} steps "
          f"({t[-1] - t[0]:.1f} s) analysed. Command line: {' '.join(header.get('argv', []))}")
    print(f"P gain {header.get('pid')}, filter cutoff {header.get('cutoff_frequency')} Hz, "
          f"action scale {header.get('action_scale')}, pitch bias {header.get('pitch_bias')}, "
          f"IMU remap {header.get('imu_remap')}")

    # ---------------------------------------------------------------- timing
    print("\n== Loop timing ==")
    per = np.diff(t)
    print(f"step work {1000 * np.mean(d['step_s']):.1f} ms mean, {1000 * np.percentile(d['step_s'], 99):.1f} ms 99th pct; "
          f"step period {1000 * np.median(per):.1f} ms median, {np.mean(per > 1.5 / fs) * 100:.1f}% late (>1.5 steps)")
    age = d["imu_age"][np.isfinite(d["imu_age"])]
    if len(age):
        print(f"IMU sample age {1000 * np.mean(age):.1f} ms mean, {1000 * np.max(age):.0f} ms max")
        if np.mean(age) > 0.015:
            hints.append(f"The IMU reading is {1000 * np.mean(age):.0f} ms old on average. In training the "
                         "gyro and accelerometer had no delay, so balance corrections arrive late.")
    if np.mean(per > 1.5 / fs) > 0.02:
        hints.append("More than 2% of steps were late: the policy saw time jump, which can cause wobble.")

    print("\nSteps per skill: " + ", ".join(
        f"{SKILLS[k]} {np.sum(skills == k)}" for k in np.unique(skills) if 0 <= k < len(SKILLS)))

    q, sent, want = stack(d, "q"), stack(d, "sent"), stack(d, "want")
    act = stack(d, "action")
    roll, pitch = tilt(d)
    cmd_norm = np.linalg.norm(np.stack([d["cmd.vx"], d["cmd.vy"], d["cmd.yaw"]], 1), axis=1)
    standing_skill = np.isin(skills, [SKILLS.index(s) for s in ("walk", "posture", "lookat")])
    still = standing_skill & ((skills != 0) | (cmd_norm < STILL_CMD))
    upright = np.abs(roll) < 30
    quiet = still & upright
    if quiet.sum() < fs * 2:
        print("\nLess than 2 s of standing still (walk at zero command, or posture): "
              "no stance or sway analysis. Leave it standing for 30 s and log again.")
        _print_hints(hints)
        return

    # ---------------------------------------------------------------- stance
    print("\n== Stance (standing still, upright) ==")
    r, p = roll[quiet], pitch[quiet]
    print(f"body roll  {np.mean(r):+6.1f} deg (+ = leaning to its right, left side up), sd {np.std(r):.1f}")
    print(f"body pitch {np.mean(p):+6.1f} deg (+ = nose down), sd {np.std(p):.1f}")
    print(f"\n{'joint':16}{'home':>7}{'sent':>7}{'real':>7}{'real-home':>10}{'sag':>6}{'policy bias':>12}   (degrees)")
    qm, sm, am = q[quiet].mean(0), sent[quiet].mean(0), act[quiet].mean(0)
    scale = header.get("action_scale") or 0.25
    for i, name in enumerate(JOINTS):
        sag = qm[i] - sm[i]
        flag = ""
        if i in LEGS and abs(deg(sag)) > 3:
            flag += " <- short of its goal"
        if i in LEGS and abs(deg(qm[i] - home[i])) > 8:
            flag += " <- far from home pose"
        print(f"{name:16}{deg(home[i]):7.1f}{deg(sm[i]):7.1f}{deg(qm[i]):7.1f}{deg(qm[i] - home[i]):+10.1f}"
              f"{deg(sag):+6.1f}{deg(am[i] * scale):+12.1f}{flag}")
    print("  sag = real - sent (gravity pulling the joint off its goal); policy bias = mean action x scale.")
    dl = qm[0:5] - home[0:5]
    dr = qm[9:14] - home[9:14]
    asym = dl - MIRROR * dr
    print("\nleft vs right (difference from home, right leg mirrored), degrees:")
    print("  " + ", ".join(f"{n} L{deg(a):+.1f}/R{deg(MIRROR[k] * b):+.1f}" for k, (n, a, b) in enumerate(zip(LEG_NAMES, dl, dr))))
    if abs(np.mean(r)) > 3:
        hints.append(f"It stands leaning {np.mean(r):+.1f} deg in roll. If the legs look symmetric (table above), "
                     "the IMU or its mounting may be off: hold it on the calibration stand and check that roll reads 0.")
    if abs(np.mean(p)) > 4:
        hints.append(f"It stands pitched {np.mean(p):+.1f} deg. The policy leans the body to make the IMU read "
                     "what it expects, so an IMU tilt shows as a body lean (--pitch_bias corrects pitch only).")
    worst = int(np.argmax(np.abs(asym)))
    if abs(deg(asym[worst])) > 5:
        hints.append(f"The legs stand differently: {LEG_NAMES[worst]} differs by {deg(asym[worst]):+.1f} deg between "
                     "left and right. Check that joint's zero on the calibration page.")
    knee_sag = deg(np.mean([qm[3] - sm[3], qm[12] - sm[12]]))
    if abs(knee_sag) > 3:
        hints.append(f"The knees sit {knee_sag:+.1f} deg off their goal on average: the servos aren't holding the "
                     "weight as stiffly as in the simulator (check -p, the battery voltage, servo temperature).")
    bias = deg(np.abs(am * scale))[LEGS]
    if bias.max() > 6:
        j = LEGS[int(np.argmax(bias))]
        hints.append(f"The policy holds {JOINTS[j]} {deg(am[j] * scale):+.1f} deg away from home all the time: "
                     "it is compensating for something it feels (lean, a stuck foot switch, a wrong zero).")

    # ---------------------------------------------------------------- sway
    print("\n== Sway (standing still) ==")
    runs = longest_runs(quiet, int(4 * fs))
    if not runs:
        print("No 4 s stretch of standing still: no sway analysis.")
        _print_hints(hints)
        return
    a, b = max(runs, key=lambda ab: ab[1] - ab[0])
    seg = slice(a, b)
    ts = t[seg] - t[a]
    rs = roll[seg]
    f, amp = spectrum(rs, fs)
    band = (f >= SWAY_BAND[0]) & (f <= SWAY_BAND[1])
    k = int(np.argmax(np.where(band, amp, 0)))
    f0 = float(f[k])
    a_roll, _ = at_freq(rs, ts, f0)
    print(f"longest still stretch: {ts[-1]:.1f} s ({SKILLS[int(skills[a])]})")
    print(f"strongest roll rocking: {f0:.2f} Hz (one side to the other every {0.5 / f0:.2f} s), "
          f"{2 * a_roll:.1f} deg peak to peak; roll sd {np.std(rs):.1f} deg")
    gx = d["gyro.x"][seg]
    print(f"roll rate (gyro x) sd {deg(np.std(gx)):.1f} deg/s")
    pc, psn = d["phase.cos"][seg], d["phase.sin"][seg]
    ph = np.unwrap(np.arctan2(psn, pc))
    gait_f = (ph[-1] - ph[0]) / (2 * np.pi * max(ts[-1], 1e-6))
    if gait_f > 0.05:
        print(f"gait clock: {gait_f:.2f} Hz")
        ratio = f0 / gait_f
        if abs(ratio - round(ratio)) < 0.12 and round(ratio) >= 1 or abs(ratio - 0.5) < 0.06:
            hints.append(f"The sway ({f0:.2f} Hz) is locked to the walk's gait clock ({gait_f:.2f} Hz): the walk "
                         "policy keeps shifting its weight in time with the clock even at zero command. Posture "
                         "has no clock: compare its log.")
    else:
        print("gait clock: stopped (not the walk)")

    print(f"\njoints swinging at {f0:.2f} Hz (degrees, peak to peak) and how late the joint follows its goal:")
    print(f"{'joint':16}{'goal':>7}{'real':>7}{'follows':>9}{'late ms':>9}{'xcorr ms':>10}")
    rows = []
    for i in LEGS:
        ag, pg = at_freq(sent[seg, i], ts, f0)
        ar, pr = at_freq(q[seg, i], ts, f0)
        late = ((pg - pr) % (2 * np.pi)) / (2 * np.pi * f0) * 1000 if ag > 1e-4 else float("nan")
        xc = lag_ms(sent[seg, i], q[seg, i], fs)
        rows.append((i, ag, ar, late, xc))
    for i, ag, ar, late, xc in sorted(rows, key=lambda r: -r[1]):
        fol = f"{ar / ag:8.0%}" if ag > 1e-4 else "     n/a"
        print(f"{JOINTS[i]:16}{2 * deg(ag):7.1f}{2 * deg(ar):7.1f} {fol}{late:9.0f}{xc:10.0f}")
    lags = [r[4] for r in rows if np.isfinite(r[4]) and r[1] > np.radians(0.3)]
    if lags and np.median(lags) > 80:
        hints.append(f"The leg joints follow their goals about {np.median(lags):.0f} ms late. Training only "
                     "delays actions by 0-40 ms; much more than the simulator's own servo lag makes a balance "
                     "loop rock. The --cutoff_frequency filter adds about 25 ms at 40 Hz: try a run without it "
                     "(DUCK_CUTOFF=none duck-skills) and compare the logs.")
    hr = [r for r in rows if JOINTS[r[0]].endswith(("hip_roll", "ankle"))]
    if hr and max(r[1] for r in hr) > np.radians(1.0):
        hints.append("Hip roll / ankle goals swing in time with the rocking: the policy is actively steering "
                     "the sway, not just being shaken by it.")

    walking = (skills == 0) & (cmd_norm > STILL_CMD)
    print("\nfoot switches:")
    for side in ("left", "right"):
        fsig = d[f"foot.{side}"]
        flips = np.sum(np.abs(np.diff(fsig[seg])) > 0.5) / max(ts[-1], 1e-6)
        print(f"  {side:5}: pressed {np.mean(fsig[quiet]) * 100:5.1f}% of the still time, {flips:.1f} changes/s")
        if walking.sum() > 2 * fs:
            print(f"         pressed {np.mean(fsig[walking]) * 100:5.1f}% of the walking time")
            if np.mean(fsig[walking]) > 0.995:
                hints.append(f"The {side} foot switch never released while walking: it is stuck, so the "
                             "policy thinks that foot is always on the ground.")
        if np.mean(fsig[quiet]) < 0.05:
            hints.append(f"The {side} foot switch read 'not touching' while standing: the policy thinks "
                         "that foot is in the air.")
        if flips > 0.5:
            fa, _ = at_freq(fsig[seg], ts, f0)
            if fa > 0.2:
                hints.append(f"The {side} foot switch flips in time with the sway: as the duck rocks, "
                             "the switch releases, the policy reacts to a 'lifted' foot, and that can keep "
                             "the rocking going. Check the switch travel / its trigger point.")
    if plot:
        _plot(plot, t, skills, roll, pitch, q, sent, d, f, amp, f0)
    _print_hints(hints)


def _print_hints(hints):
    print("\n== Hints ==")
    if not hints:
        print("Nothing stands out.")
    for h in hints:
        print(" - " + h)


def _plot(path, t, skills, roll, pitch, q, sent, d, f, amp, f0):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(no matplotlib: no plot; pip install matplotlib, or copy the log to a Mac)")
        return
    fig, ax = plt.subplots(5, 1, figsize=(11, 13), sharex=False)
    ax[0].plot(t, roll, label="roll")
    ax[0].plot(t, pitch, label="pitch")
    for k in np.unique(skills):
        m = skills == k
        if m.any():
            ax[0].fill_between(t, -40, 40, where=m, alpha=0.06, step="mid")
    ax[0].set_ylabel("deg")
    ax[0].set_ylim(-40, 40)
    ax[0].legend(loc="upper right")
    ax[0].set_title("body tilt (shading = skill)")
    for i, c in ((1, "C0"), (10, "C1")):
        ax[1].plot(t, np.degrees(sent[:, i]), c, ls="--", lw=0.8, label=f"{JOINTS[i]} goal")
        ax[1].plot(t, np.degrees(q[:, i]), c, label=f"{JOINTS[i]} real")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].set_title("hip roll: goal vs real")
    for i, c in ((4, "C0"), (13, "C1")):
        ax[2].plot(t, np.degrees(sent[:, i]), c, ls="--", lw=0.8, label=f"{JOINTS[i]} goal")
        ax[2].plot(t, np.degrees(q[:, i]), c, label=f"{JOINTS[i]} real")
    ax[2].legend(loc="upper right", fontsize=8)
    ax[2].set_title("ankles: goal vs real")
    ax[3].plot(t, d["foot.left"] + 0.05, label="left foot")
    ax[3].plot(t, d["foot.right"] - 0.05, label="right foot")
    ax[3].legend(loc="upper right")
    ax[3].set_title("foot switches (1 = pressed)")
    ax[4].plot(f, amp)
    ax[4].axvline(f0, color="r", lw=0.8)
    ax[4].set_xlim(0, 8)
    ax[4].set_xlabel("Hz")
    ax[4].set_title(f"roll spectrum, longest still stretch (peak {f0:.2f} Hz)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"\nPlot saved to {path}")


def selftest(folder):
    """A made-up log: crouched stance, 1 Hz sway steered by hip roll, a stuck right foot switch."""
    from run_log import COLUMNS, RunLog

    home = [0.002, 0.053, -0.63, 1.368, -0.784, 0, 0, 0, 0, -0.003, -0.065, 0.635, 1.379, -0.796]
    log = RunLog(folder, {"home": home, "control_freq": 50, "pid": [32, 0, 0], "cutoff_frequency": 40,
                          "action_scale": 0.25, "argv": ["--selftest"]})
    rng = np.random.default_rng(0)
    home = np.array(home)
    lag = 4  # steps
    hist = []
    for n in range(50 * 30):
        tt = n / 50
        sway = np.sin(2 * np.pi * 1.0 * tt)
        action = np.zeros(14)
        action[[1, 10]] = 0.3 * sway
        action[[4, 13]] = 0.15 * sway
        action[[3, 12]] = 0.2  # bends the knees a bit more than home
        want = home + 0.25 * action
        hist.append(want)
        got = hist[max(0, len(hist) - 1 - lag)] + np.where(np.arange(14) == 3, -0.07, 0) + rng.normal(0, 0.003, 14)
        roll = np.radians(3.0) * np.sin(2 * np.pi * 1.0 * (tt - 0.1)) + np.radians(2)
        obs = np.zeros(101)
        obs[0] = 3.0 * np.cos(2 * np.pi * tt) * 0.3
        obs[3:6] = [0.0, 9.81 * np.sin(roll), 9.81 * np.cos(roll)]
        obs[13:27] = got - home
        obs[97] = 1.0 if (sway > -0.5) else 0.0
        obs[98] = 1.0
        log.step(step_s=0.009, skill="posture", kp=32, commands=np.zeros(7), obs=obs, action=action,
                 want=want, sent=want, imu_age=0.018)
        log.t0 -= 0.02  # pretend 20 ms passed
    log.close()
    assert len(COLUMNS) == len(log.header["columns"])
    return log.path


def newest(folder):
    logs = sorted(glob.glob(os.path.join(os.path.expanduser(folder), "*.bin")))
    return logs[-1] if logs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", help="a .bin (or .json) from ~/duck_logs; default the newest")
    ap.add_argument("--dir", default="~/duck_logs")
    ap.add_argument("--skill", choices=SKILLS, help="only the steps of this skill")
    ap.add_argument("--start", type=float, help="from this many seconds into the log")
    ap.add_argument("--end", type=float, help="to this many seconds into the log")
    ap.add_argument("--plot", help="save a PNG of tilt, hip roll, ankles, foot switches and the sway spectrum")
    ap.add_argument("--events", action="store_true", help="also list what the app printed, with times")
    ap.add_argument("--selftest", action="store_true", help="write a made-up log to /tmp and report on it")
    a = ap.parse_args()
    if a.selftest:
        a.log = selftest("/tmp/duck_logs_selftest")
    path = a.log or newest(a.dir)
    if not path:
        sys.exit(f"No logs in {a.dir}. Run the skills app first (it logs by default).")
    d, header = load(path)
    print(f"Log: {path}")
    if a.events:
        for tt, text in header.get("events", []):
            print(f"  {tt:8.2f} s  {text}")
    report(d, header, a.skill, a.start, a.end, a.plot)


if __name__ == "__main__":
    main()
