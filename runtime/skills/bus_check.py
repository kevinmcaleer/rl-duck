"""Check the servo bus: which program has the port open, and which servos answer.

skills.py runs this by itself when the servos fail at start-up (before the
first step, in set_kps say). It can also be run on its own:

    python ~/rl-duck/runtime/skills/bus_check.py [--port /dev/ttyACM0]
    python ~/rl-duck/runtime/skills/bus_check.py --watch   # keep reading, Ctrl+C stops

--watch reads every servo over and over and prints, once a second, the missed
replies per servo and the lowest supply voltage seen. Wiggle each servo lead
and move the legs by hand while it runs: a servo whose count jumps when you
touch its lead has a bad plug or cable.

It talks to the bus with rl-duck's own Feetech code (runtime/calibrate/feetech.py),
not rustypot, and asks each servo three times for its position, voltage and
temperature.
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "calibrate"))

# Same IDs as the runtime (rustypot_position_hwi.py).
SERVOS = {
    "left_hip_yaw": 20, "left_hip_roll": 21, "left_hip_pitch": 22, "left_knee": 23,
    "left_ankle": 24, "neck_pitch": 30, "head_pitch": 31, "head_yaw": 32, "head_roll": 33,
    "right_hip_yaw": 10, "right_hip_roll": 11, "right_hip_pitch": 12, "right_knee": 13,
    "right_ankle": 14,
}
TRIES = 3


def port_users(port):
    """Other processes with the serial port open: [(pid, command line)]."""
    try:
        target = os.path.realpath(port)
    except OSError:
        return []
    me = os.getpid()
    users = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        fd_dir = f"/proc/{pid}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                if os.path.realpath(os.path.join(fd_dir, fd)) == target:
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                    users.append((int(pid), cmd))
                    break
            except OSError:
                continue
    return users


def check(port="/dev/ttyACM0", bus=None):
    """Print what is wrong with the bus. Returns True if every servo answered every time."""
    print(f"Checking the servo bus on {port} ...")
    users = port_users(port)
    if users:
        print("  Another program has the servo port open, and two programs on one bus")
        print("  garble each other's replies. Stop it first (Ctrl+C in its terminal, or kill <pid>):")
        for pid, cmd in users:
            print(f"    pid {pid}: {cmd}")
    if bus is None:
        try:
            from feetech import FeetechBus

            bus = FeetechBus(port)
        except Exception as e:  # noqa: BLE001
            print(f"  Can't open {port}: {e}")
            print("  Is the servo board's USB plugged in and the servo power on?")
            return False
    bad, volts = [], []
    for name, sid in SERVOS.items():
        ok, err, st = 0, "", None
        for _ in range(TRIES):
            try:
                st = bus.read_status(sid)
                ok += 1
            except Exception as e:  # noqa: BLE001
                err = str(e) or type(e).__name__
        if st is not None:
            volts.append((st["volt"], name, sid))
        if ok < TRIES:
            bad.append((name, sid, TRIES - ok, err))
    if not bad:
        print(f"  All {len(SERVOS)} servos answered {TRIES} times out of {TRIES}.")
    elif len(bad) == len(SERVOS):
        print("  No servo answered. Check the servo power switch and battery, the board's")
        print("  USB cable, and the lead from the board to the first servo.")
    else:
        print("  Servos that missed replies:")
        for name, sid, n, err in bad:
            print(f"    {name} (ID {sid}): {n}/{TRIES} failed ({err})")
        print("  Reseat those plugs, and the cable between them and the servo before them in the chain.")
    if volts:
        lo = min(volts)
        hi = max(volts)
        print(f"  Servo supply voltage: {lo[0]:.1f} to {hi[0]:.1f} V (lowest at {lo[1]}, ID {lo[2]}).")
        if lo[0] < 7.0:
            print("  That's low for a 2S pack (about 7.4 V nominal, 8.4 V full): charge the cells.")
    return not bad and not users


def watch(port="/dev/ttyACM0"):
    """Read every servo over and over; print missed replies and the lowest voltage each second."""
    users = port_users(port)
    if users:
        print("Another program has the servo port open: stop it first.")
        for pid, cmd in users:
            print(f"  pid {pid}: {cmd}")
        return False
    from feetech import FeetechBus

    bus = FeetechBus(port)
    total = {name: 0 for name in SERVOS}
    reads = 0
    low = None
    print("Reading all servos over and over. Wiggle each lead and move the legs by hand. Ctrl+C stops.")
    try:
        while True:
            missed = {}
            lo_sec = None
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                for name, sid in SERVOS.items():
                    try:
                        v = bus.read_status(sid)["volt"]
                        if lo_sec is None or v < lo_sec[0]:
                            lo_sec = (v, name)
                    except Exception:  # noqa: BLE001
                        missed[name] = missed.get(name, 0) + 1
                        total[name] += 1
                reads += 1
            if lo_sec is not None and (low is None or lo_sec[0] < low[0]):
                low = lo_sec
            miss = ", ".join(f"{n} (ID {SERVOS[n]}) {k}" for n, k in missed.items()) or "none"
            volt = f"{lo_sec[0]:.1f} V" if lo_sec else "no reply"
            print(f"  lowest {volt}  missed this second: {miss}")
    except KeyboardInterrupt:
        pass
    print(f"\n{reads} rounds of all {len(SERVOS)} servos.")
    bad = {n: k for n, k in total.items() if k}
    if bad:
        print("Missed replies in total:")
        for n, k in sorted(bad.items(), key=lambda x: -x[1]):
            print(f"  {n} (ID {SERVOS[n]}): {k}")
    else:
        print("No missed replies.")
    if low:
        print(f"Lowest voltage seen: {low[0]:.1f} V at {low[1]}.")
    return not bad


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--watch", action="store_true", help="keep reading until Ctrl+C (wiggle the cables)")
    a = p.parse_args()
    sys.exit(0 if (watch(a.port) if a.watch else check(a.port)) else 1)


if __name__ == "__main__":
    main()
