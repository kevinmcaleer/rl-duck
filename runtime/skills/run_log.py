"""Flight recorder for the skills app: what the duck was told against what it did.

skills.py writes one row per control step (50 a second) to
~/duck_logs/<date>-<time>.bin, with a .json beside it naming the columns.
Rows are float32, so a minute is about 1.7 MB. The file is flushed every
second, so a log survives a Pi reset up to the last second before it.

Columns (see COLUMNS): time, how long the step took, which skill ran, the
7-number command, IMU gyro and accel as the policy saw them, how old the IMU
sample was, the 14 joint angles and speeds the servos reported, the policy's
14 actions, the target it asked for (home pose + action x scale), the target
really sent to the servos (after the speed limit, the low-pass filter and the
head commands), the foot switches and the gait phase.

Read it with runtime/diagnose/run_report.py (on the Pi or a Mac):

    python ~/rl-duck/runtime/diagnose/run_report.py              # newest log
    python ~/rl-duck/runtime/diagnose/run_report.py --plot sway.png

or in Python: load(path) -> (dict of column name -> array, header dict).
"""

import json
import os
import time

import numpy as np

JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
SKILLS = ["walk", "posture", "sit", "getup", "rollover", "safefall", "express", "lookat", "oneleg", "jump"]


def _cols(prefix, names):
    return [f"{prefix}.{n}" for n in names]


COLUMNS = (
    ["t", "step_s", "skill", "kp"]
    + _cols("cmd", ["vx", "vy", "yaw", "neck", "head_pitch", "head_yaw", "head_roll"])
    + _cols("gyro", "xyz") + _cols("acc", "xyz") + ["imu_age"]
    + _cols("q", JOINTS)        # joint angle the servo reported (rad, model frame)
    + _cols("dq", JOINTS)       # joint speed the servo reported (rad/s)
    + _cols("action", JOINTS)   # raw policy output
    + _cols("want", JOINTS)     # home pose + action x action scale
    + _cols("sent", JOINTS)     # goal written to the servo
    + ["foot.left", "foot.right", "phase.cos", "phase.sin"]
)
KEEP_LOGS = 40  # older logs in the folder are deleted when a new one starts
FLUSH_EVERY = 1.0  # s


class RunLog:
    def __init__(self, folder="~/duck_logs", meta=None):
        self.folder = os.path.expanduser(folder)
        os.makedirs(self.folder, exist_ok=True)
        self._prune()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.path = os.path.join(self.folder, stamp + ".bin")
        header = {
            "columns": COLUMNS,
            "joints": JOINTS,
            "skills": SKILLS,
            "dtype": "float32",
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "events": [],
        }
        header.update(meta or {})
        self.header = header
        self.home = np.asarray(header.get("home", np.zeros(len(JOINTS))), dtype=float)
        self.t0 = time.time()
        self._f = open(self.path, "wb")
        self._row = np.zeros(len(COLUMNS), dtype=np.float32)
        self._last_flush = self.t0
        self.rows = 0
        self._write_header()
        print(f"Logging every step to {self.path}")

    def _prune(self):
        try:
            logs = sorted(f for f in os.listdir(self.folder) if f.endswith(".bin"))
        except OSError:
            return
        for old in logs[: max(0, len(logs) - (KEEP_LOGS - 1))]:
            for ext in (".bin", ".json"):
                try:
                    os.remove(os.path.join(self.folder, old[:-4] + ext))
                except OSError:
                    pass

    def _write_header(self):
        self.header["rows"] = self.rows
        tmp = self.path[:-4] + ".json.tmp"
        with open(tmp, "w") as f:
            json.dump(self.header, f, indent=1)
        os.replace(tmp, self.path[:-4] + ".json")

    def event(self, text):
        """Something worth seeing on the timeline (skill switch, fall, pause)."""
        self.header["events"].append([round(time.time() - self.t0, 3), str(text)])

    def step(self, *, step_s, skill, kp, commands, obs, action, want, sent, imu_age=float("nan")):
        """One control step. obs is the policy's 101-number observation."""
        r = self._row
        n = len(commands)
        j = len(JOINTS)
        r[0] = time.time() - self.t0
        r[1] = step_s
        r[2] = SKILLS.index(skill) if skill in SKILLS else -1
        r[3] = kp
        k = 4
        r[k:k + 7] = commands[:7]
        k += 7
        r[k:k + 6] = obs[0:6]
        k += 6
        r[k] = imu_age
        k += 1
        base = 6 + n
        r[k:k + j] = obs[base:base + j] + self.home  # obs holds q - home
        k += j
        r[k:k + j] = obs[base + j:base + 2 * j] / 0.05  # obs holds dq x 0.05
        k += j
        r[k:k + j] = action
        k += j
        r[k:k + j] = want
        k += j
        r[k:k + j] = sent
        k += j
        r[k:k + 4] = obs[-4:]  # feet 2, phase 2
        r.tofile(self._f)
        self.rows += 1
        now = time.time()
        if now - self._last_flush > FLUSH_EVERY:
            self.flush()

    def flush(self):
        try:
            self._f.flush()
            self._write_header()
            self._last_flush = time.time()
        except OSError as e:  # SD card full: stop logging, keep the duck going
            print(f"Run log stopped: {e}")
            self.step = lambda **k: None

    def close(self):
        try:
            self.flush()
            self._f.close()
            print(f"Run log: {self.rows} steps in {self.path}")
        except (OSError, ValueError):
            pass


def load(path):
    """(columns dict name -> array, header). path: the .bin or .json."""
    base = path
    for ext in (".bin", ".json"):
        if base.endswith(ext):
            base = base[: -len(ext)]
    with open(base + ".json") as f:
        header = json.load(f)
    cols = header["columns"]
    raw = np.fromfile(base + ".bin", dtype=np.float32)
    rows = len(raw) // len(cols)
    data = raw[: rows * len(cols)].reshape(rows, len(cols)).astype(float)
    return {c: data[:, i] for i, c in enumerate(cols)}, header
