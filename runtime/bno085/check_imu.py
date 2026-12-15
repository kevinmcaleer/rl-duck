"""Check the IMU (BNO055 or BNO085) is giving the policy what it expects.

Run on the duck, from ~/Open_Duck_Mini_Runtime with the runtime venv active:

    python scripts/check_imu.py            # guided pose check
    python scripts/check_imu.py --stream   # just print readings at 10 Hz

The policy wants the duck body frame: x forward, y left, z up.
accelero includes gravity, so standing still and upright reads (0, 0, +9.81).
"""

import argparse
import time

import numpy as np

from mini_bdx_runtime.duck_config import DuckConfig
from mini_bdx_runtime.raw_imu import Imu

AXES = ["+x", "-x", "+y", "-y", "+z", "-z"]


def mean_reading(imu, seconds=1.5, rate=50):
    gyro, acc = [], []
    end = time.time() + seconds
    while time.time() < end:
        d = imu.get_data()
        gyro.append(np.array(d["gyro"], dtype=float))
        acc.append(np.array(d["accelero"], dtype=float))
        time.sleep(1 / rate)
    return np.mean(gyro, axis=0), np.mean(acc, axis=0), np.std(acc, axis=0)


def dominant(v):
    i = int(np.argmax(np.abs(v)))
    return ("+" if v[i] >= 0 else "-") + "xyz"[i]


def measure_rate(imu, seconds=2.0):
    seen, last, end = 0, None, time.time() + seconds
    while time.time() < end:
        d = imu.get_data()
        cur = id(d)
        if cur != last:
            seen += 1
            last = cur
        time.sleep(0.001)
    return seen / seconds


def pose(imu, prompt, expect_axis):
    input(f"\n{prompt}\n  Hold it still, then press Enter ...")
    gyro, acc, std = mean_reading(imu)
    got = dominant(acc)
    ok = got == expect_axis
    print(f"  accelero = {np.round(acc, 2)}  (|a| = {np.linalg.norm(acc):.2f} m/s^2)")
    print(f"  gyro     = {np.round(gyro, 3)} rad/s")
    print(f"  gravity reads on {got}, expected {expect_axis}:  {'OK' if ok else 'WRONG'}")
    return got, ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--duck_config_path", default=None)
    args = parser.parse_args()

    cfg = DuckConfig(config_json_path=args.duck_config_path) if args.duck_config_path else DuckConfig()
    imu = Imu(50, upside_down=cfg.imu_upside_down)
    print(f"IMU type: {imu.imu_type}, imu_upside_down={cfg.imu_upside_down}")
    time.sleep(0.5)
    print(f"Fresh samples per second: {measure_rate(imu):.1f} (want 50 or more; the worker polls at 100 Hz)")

    if args.stream:
        while True:
            d = imu.get_data()
            print("gyro", np.round(d["gyro"], 3), " accelero", np.round(d["accelero"], 2))
            time.sleep(0.1)

    results = [
        pose(imu, "1/3  Stand the duck upright on a flat table.", "+z"),
        pose(imu, "2/3  Stand the duck on its TAIL end, beak pointing straight at the ceiling.", "+x"),
        pose(imu, "3/3  Lay the duck on its RIGHT side (left side facing the ceiling).", "+y"),
    ]
    # The accelerometer reads +g along whichever body axis points up.
    # Upright: +z up. Beak at the ceiling: forward (+x) up. On its right
    # side: left (+y) up.

    print("\nNow the gyro sign check. Stand the duck upright again.")
    input("Press Enter, then within 2 s turn the duck LEFT (anticlockwise seen from above) ...")
    peak = np.zeros(3)
    end = time.time() + 2.5
    while time.time() < end:
        g = np.array(imu.get_data()["gyro"], dtype=float)
        if np.abs(g).max() > np.abs(peak).max():
            peak = g
        time.sleep(0.01)
    yaw_ok = dominant(peak) == "+z"
    print(f"  peak gyro {np.round(peak, 2)} -> {dominant(peak)}, expected +z: {'OK' if yaw_ok else 'WRONG'}")

    if all(ok for _, ok in results) and yaw_ok:
        print("\nAll good: the IMU frame matches what the policy was trained on.")
        return

    # Build the correction: which measured axis each body axis actually shows up on.
    up_z, back_x, side_y = (r[0] for r in results)
    print("\nFrame mismatch. Measured: upright->%s, on-back->%s, right-side->%s" % (up_z, back_x, side_y))
    meas = {}
    for body_axis, sign, got in (("z", 1, up_z), ("x", 1, back_x), ("y", 1, side_y)):
        s = (1 if got[0] == "+" else -1) * sign
        meas[body_axis] = (s, "xyz".index(got[1]))
    rows = []
    for body_axis in "xyz":
        s, idx = meas[body_axis]
        row = [0, 0, 0]
        row[idx] = s
        rows.append(row)
    fix = np.array(rows, dtype=float)
    if not np.isclose(np.linalg.det(fix), 1.0):
        print("Could not derive a clean rotation from those poses, re-run and hold each pose squarely.")
        return
    if imu.imu_type != "bno085":
        print("This is a BNO055: fix it with imu_upside_down in ~/duck_config.json or the axis_remap in raw_imu.py.")
        return
    current = imu.remap
    new = fix @ current
    flat = ",".join(str(int(v)) for v in new.flatten())
    print("Add this before running the walk script (or to ~/.bashrc):")
    print(f'    export DUCK_IMU_REMAP="{flat}"')
    print("then run this check again.")


if __name__ == "__main__":
    main()
