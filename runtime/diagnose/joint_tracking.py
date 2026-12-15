"""Compare commanded and actual joint positions from a walk run.

Record on the Pi (Ctrl-C to stop; it writes robot_saved_obs.pkl in the current folder):

    cd ~/Open_Duck_Mini_Runtime/scripts
    python v2_rl_walk_mujoco.py --onnx_model_path ~/walk_m1.onnx -p 32 --cutoff_frequency 40 --save_obs 1

Then:

    python ~/rl-duck/runtime/diagnose/joint_tracking.py robot_saved_obs.pkl

For each joint it prints how far the target swings, how far the servo really
swings, the ratio between them and the average error. A healthy joint follows
most of its target swing. A joint that barely moves while its target swings
points to that servo, its wiring or its settings. A joint whose target barely
swings points to the policy.
"""

import pickle
import sys

import numpy as np

JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
# The walk's 101-number observation: gyro 3, accel 3, commands 7,
# joint pos - home 14, joint vel 14, 3 past actions 42, motor targets 14,
# feet contacts 2, phase 2.
POS = slice(13, 27)
TARGETS = slice(83, 97)
CONTACTS = slice(97, 99)

# The walk's home pose (init_pos in v2_rl_walk_mujoco.py).
HOME = np.array([
    0.002, 0.053, -0.63, 1.368, -0.784,
    0.0, 0.0, 0.0, 0.0,
    -0.003, -0.065, 0.635, 1.379, -0.796,
])


def main(path):
    obs = np.array(pickle.load(open(path, "rb")), dtype=float)
    if obs.ndim != 2 or obs.shape[1] != 101:
        sys.exit(f"Expected N x 101 observations, got {obs.shape}")
    # Skip the first second while the policy settles.
    obs = obs[50:] if len(obs) > 100 else obs
    actual = obs[:, POS] + HOME
    target = obs[:, TARGETS]
    print(f"{len(obs)} steps ({len(obs) / 50:.1f} s at 50 Hz)\n")
    print(f"{'joint':18} {'target swing':>12} {'actual swing':>12} {'follows':>8} {'mean error':>10}")
    for i, name in enumerate(JOINTS):
        ts = np.percentile(target[:, i], 95) - np.percentile(target[:, i], 5)
        as_ = np.percentile(actual[:, i], 95) - np.percentile(actual[:, i], 5)
        err = np.mean(np.abs(target[:, i] - actual[:, i]))
        ratio = as_ / ts if ts > 1e-3 else float("nan")
        flag = "  <-- check" if (ts > 0.05 and ratio < 0.5) or err > 0.15 else ""
        print(f"{name:18} {ts:12.3f} {as_:12.3f} {ratio:8.0%} {err:10.3f}{flag}")
    c = obs[:, CONTACTS]
    print(f"\nfoot switches pressed: left {c[:, 0].mean():.0%}, right {c[:, 1].mean():.0%} of the time")
    print("(swing and error in radians; swing = 5th to 95th percentile)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    legs = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
    fig, axes = plt.subplots(5, 2, figsize=(12, 12), sharex=True)
    t = np.arange(len(obs)) / 50
    for k, i in enumerate(legs):
        ax = axes[k % 5, k // 5]
        ax.plot(t, target[:, i], label="target")
        ax.plot(t, actual[:, i], label="actual")
        ax.set_title(JOINTS[i], fontsize=9)
    axes[0, 0].legend()
    fig.tight_layout()
    out = path.rsplit(".", 1)[0] + "_tracking.png"
    fig.savefig(out, dpi=80)
    print(f"plot: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "robot_saved_obs.pkl")
