"""Pretend policies: made-up joint motions per skill, so the page has something to show.

Nothing here is learned or physical. The name of the skill comes from the file
name (walk_m6b.onnx -> walk) or from "sim:<skill>".
"""
import math
import os

import numpy as np

# joint order: left leg 0-4 (hip yaw, roll, pitch, knee, ankle), head 5-8, right leg 9-13
L_PITCH, L_KNEE, L_ANKLE, R_PITCH, R_KNEE, R_ANKLE = 2, 3, 4, 11, 12, 13
L_ROLL, R_ROLL = 1, 10


def _bend(a, amount, scale):
    """Knees bent by `amount` rad (both legs), in action units for this scale."""
    a[L_PITCH] -= amount * 0.5 / scale
    a[L_KNEE] += amount / scale
    a[L_ANKLE] -= amount * 0.5 / scale
    a[R_PITCH] += amount * 0.5 / scale
    a[R_KNEE] += amount / scale
    a[R_ANKLE] -= amount * 0.5 / scale


class OnnxInfer:
    def __init__(self, path, awd=True):
        base = os.path.basename(str(path))
        self.skill = base.split(":", 1)[1] if base.startswith("sim:") else base.split("_")[0].split(".")[0]
        self.t0 = None

    def infer(self, obs):
        cmd = obs[6:13]
        phase = obs[-2:]
        a = np.zeros(14)
        s = self.skill
        if s == "walk":  # scale 0.25
            ang = math.atan2(phase[1], phase[0])
            speed = 0.3 + min(1.0, abs(cmd[0]) / 0.15 + abs(cmd[2]))
            sw = math.sin(ang) * speed
            a[L_PITCH] += -1.2 * sw
            a[L_KNEE] += 1.6 * max(0.0, sw)
            a[R_PITCH] += -1.2 * sw
            a[R_KNEE] += 1.6 * max(0.0, -sw)
            a[L_ROLL] += 0.4 * cmd[1] / 0.2
            a[R_ROLL] += 0.4 * cmd[1] / 0.2
        elif s in ("posture", "express", "lookat", "oneleg"):  # height cmd[0] -1..1
            _bend(a, -0.35 * cmd[0], 0.25 if s != "oneleg" else 0.5)
            if s == "express":
                a[L_ROLL] += cmd[1] * 0.8
                a[R_ROLL] += cmd[1] * 0.8
            if s == "lookat":
                a[7] = cmd[1] * 0.6  # head yaw (x1.5 scale for the head)
                a[6] = -cmd[2] * 0.4
            if s == "oneleg" and cmd[1]:
                k = L_KNEE if cmd[1] > 0 else R_KNEE
                a[k] += 0.8 / 0.5
        elif s == "sit":  # scale 1.0
            _bend(a, 0.9, 1.0)
        elif s == "jump":
            _bend(a, 0.5 if cmd[1] > 0 else 0.0, 1.0)
        elif s in ("getup", "rollover", "safefall"):
            _bend(a, 0.6, 1.0)
        return a
