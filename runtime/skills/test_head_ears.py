"""python3 -m unittest test_head_ears   (needs numpy; no duck)

Checks the head's directions against the duck's own model: a wrong sign would
make face follow run away from the face instead of towards it.
"""
import json
import os
import unittest
from unittest import mock

import numpy as np

import head_ears
from head_ears import EarMoves, HeadControl

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calibrate", "web", "duck_model.json")
DT = 0.02


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def head_axes(command):
    """Where the face points and where the left ear is, for [neck, pitch, yaw, roll]."""
    with open(MODEL) as f:
        model = json.load(f)
    q = dict(zip(("neck_pitch", "head_pitch", "head_yaw", "head_roll"), command))
    out = []
    for b in model["bodies"]:
        r = (rot(model["base"]["quat"]) if b["parent"] < 0 else out[b["parent"]]) @ rot(b["quat"])
        if b.get("joint"):
            a = np.array(b["joint"]["axis"]) / np.linalg.norm(b["joint"]["axis"])
            t = q.get(b["joint"]["name"], 0.0)
            r = r @ rot([np.cos(t / 2), *(np.sin(t / 2) * a)])
        out.append(r)
        if b["name"] == "head_assembly":
            return r @ [0, 0, -1], r @ [0, 1, 0]


def settle(head):
    for _ in range(200):
        out = head.step(DT)
    return out


class Head(unittest.TestCase):
    def test_directions(self):
        h = HeadControl()
        h.aim([1, 0, 0])
        self.assertGreater(head_axes(settle(h))[0][1], 0.3)  # left
        h.aim([0, 1, 0])
        self.assertGreater(head_axes(settle(h))[0][2], 0.3)  # up
        h.aim([0, 0, 1])
        self.assertGreater(head_axes(settle(h))[1][2], 0.3)  # left ear up = tilted right

    def test_limits(self):
        h = HeadControl()
        h.aim([1, 1, 1])
        h.play("nod")
        for _ in range(200):
            self.assertTrue(np.all(np.abs(h.step(DT)) <= [0, 0.601, 0.501, 0.401]))

    def test_follow_centres_the_face(self):
        """Face seen through the model's head, with pictures 0.2 s apart and 0.2 s old."""
        yaw, pitch = 0.4, 0.3
        face_dir = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
        h = HeadControl()
        seen = [(0.5, 0.5)] * 2
        for n in range(1, 30):
            for _ in range(10):
                cmd = h.step(DT)
            fwd, left = head_axes(cmd)
            up = np.cross(fwd, left)
            seen.append((0.5 - np.arctan2(face_dir @ left, face_dir @ fwd) / head_ears.VIEW[0],
                         0.5 - np.arctan2(face_dir @ up, face_dir @ fwd) / head_ears.VIEW[1]))
            h.follow(seen[-2], n)
        self.assertLess(abs(seen[-1][0] - 0.5), 0.1)
        self.assertLess(abs(seen[-1][1] - 0.5), 0.1)


class Ears(unittest.TestCase):
    def test_moves_and_rests(self):
        with mock.patch.object(head_ears.time, "time") as clock:
            clock.return_value = 0.0
            e = EarMoves()
            self.assertIsNone(e.step())
            e.toggle()
            got = []
            for i in range(3000):
                clock.return_value = i * DT
                got.append(e.step())
            self.assertTrue(all(0 <= v <= 1 for g in got for v in g))
            self.assertGreater(max(g[0] for g in got), 0.4)
            self.assertGreater(sum(g == (0, 0) for g in got), 1000)  # mostly still
            e.toggle()
            self.assertIsNone(e.step())


if __name__ == "__main__":
    unittest.main()
