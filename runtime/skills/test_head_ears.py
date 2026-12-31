"""python3 -m unittest test_head_ears   (needs numpy; no duck)

Checks the head's directions against the duck's own model: a wrong sign would
make face follow run away from the face instead of towards it.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import head_ears
from head_ears import DirectionCheck, EarMoves, HeadControl, directions

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "camera"))
import camera_server  # noqa: E402
from camera_server import picture_shift  # noqa: E402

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


class Duck:
    """Head servos that trail their orders and stop short, and a camera whose picture moves by `shift` per rad."""

    def __init__(self, shift, lag=0.2, search=0.3, sag=(0.0, 0.0)):
        self.shift, self.lag, self.search, self.sag = np.array(shift, dtype=float), lag, search, np.array(sag)
        self.h, self.t, self.head = HeadControl(), 0.0, -np.array(sag)
        self.orders = [np.zeros(2)] * 3  # 0.04 s on the bus, then the servo eases there over `lag`
        self.room = np.kron(np.random.default_rng(1).random((40, 40)), np.ones((12, 12)))  # a wall with detail in it

    def step(self):
        with mock.patch.object(head_ears.time, "time", lambda: self.t):
            self.h.step(DT, self.head)
        self.orders = self.orders[1:] + [self.h.pos[:2].copy()]
        self.head = self.head + (self.orders[0] - self.sag - self.head) * min(1, DT / self.lag)
        self.t += DT

    def grey(self):
        dx, dy = np.round(self.shift @ self.head * (120, 160)).astype(int)
        return self.room[160 - dy:320 - dy, 160 - dx:280 - dx]

    def run_check(self):
        check, last = DirectionCheck(), None
        self.h.check = check
        while not check.done:
            self.step()
            if check.ask is not None:
                new = self.grey()
                check.answer(check.ask, (0, 0) if last is None else picture_shift(last, new))
                last = new
        self.h.check = None
        self.h.target = np.zeros(3)
        return check.shift

    def follow(self, face, seconds=12):
        """(worst distance from a still face over the last 4 s, furthest past it), rad."""
        found, n, off = [], 0, []
        for i in range(round(seconds / DT)):
            self.step()
            off.append(np.array(face) - self.head)
            if i % round(self.search / DT) == 0:
                x, y = 0.5 - self.shift @ off[-1]
                n += 1
                found.append((self.t + self.search, (x, y) if 0 < x < 1 and 0 < y < 1 else None, n, self.t))
            while found and found[0][0] <= self.t:
                _, where, k, at = found.pop(0)
                with mock.patch.object(head_ears.time, "time", lambda: self.t):
                    self.h.follow(where, k, at)
        off = np.array(off)
        return np.abs(off[-200:]).max(), (-off * np.sign(face)).max()


USUAL = np.diag([1 / head_ears.VIEW[0], 1 / head_ears.VIEW[1]])


class Follow(unittest.TestCase):
    FACE = (0.2, 0.12)

    def test_slow_pictures_dont_make_it_swing(self):
        for lag in (0.05, 0.2, 0.4):
            for search in (0.2, 0.4, 0.7):
                for view in (0.7, 1.0, 1.4):  # a camera that sees more or less than assumed
                    for sag in ((0, 0), (0.05, 0.12)):
                        with self.subTest(lag=lag, search=search, view=view, sag=sag):
                            left, past = Duck(USUAL * view, lag, search, sag).follow(self.FACE)
                            self.assertLess(left, 0.09)
                            self.assertLess(past, 0.07)  # 4 degrees

    def test_check_finds_the_directions(self):
        for name, shift in (("usual", USUAL), ("yaw reversed", USUAL * [-1, 1]), ("pitch reversed", USUAL * [1, -1]),
                            ("both reversed", -USUAL), ("on its side", USUAL[::-1] * [1, -1])):
            with self.subTest(name):
                d = Duck(shift)
                if name != "usual":
                    self.assertGreater(Duck(shift).follow(self.FACE)[0], 0.15)  # unchecked, it turns away
                got = d.run_check()
                self.assertIsNotNone(got)
                np.testing.assert_allclose(got, shift, atol=0.15)
                d.h.ways = directions(got)
                self.assertLess(d.follow(self.FACE)[0], 0.09)

    def test_a_poor_measurement_only_gives_directions(self):
        """What Kev's duck measured: 2.5 times too much pitch, 0.6 of the yaw, and some of each in the other."""
        np.testing.assert_array_equal(directions([[0.76, -0.20], [-0.38, 2.72]]), np.eye(2))
        self.assertIsNone(directions([[0.76, 0.9], [0.8, 0.9]]))

    def test_check_gives_up_when_it_cant_tell(self):
        for moves in (lambda i: (0, 0), lambda i: np.random.default_rng(i).uniform(-0.4, 0.4, 2)):
            c = DirectionCheck()
            while not c.done:
                c.step(DT)
                if c.ask is not None:
                    c.answer(c.ask, moves(c.ask))
            self.assertIsNone(c.shift)
            self.assertEqual(c.tries, c.TRIES)
        c = DirectionCheck()  # no camera
        for _ in range(1000):
            c.step(DT)
        self.assertTrue(c.done)

    def test_remembers(self):
        path = os.path.join(tempfile.mkdtemp(), "f.json")
        a, b, c = HeadControl(), HeadControl(), HeadControl()
        a.ways = -np.eye(2)
        a.save(90, path)
        b.load(90, path)
        c.load(0, path)
        self.assertTrue(b.checked and not c.checked)
        np.testing.assert_array_equal(b.ways, -np.eye(2))

    def test_picture_shift_with_somebody_moving(self):
        room = np.kron(np.random.default_rng(2).random((30, 30)), np.ones((10, 10)))
        a, b = room[60:220, 60:180].copy(), room[45:205, 80:200].copy()  # moved 20 left, 15 down
        a[60:120, 30:60], b[60:120, 60:90] = 1.0, 1.0
        x, y = picture_shift(a, b)[0]
        self.assertAlmostEqual(x * 120, -20, delta=2)
        self.assertAlmostEqual(y * 160, 15, delta=2)


class SimCheck(unittest.TestCase):
    def test_with_somebody_walking_about(self):
        """The pretend camera's person keeps walking through the check: right or no answer, never wrong."""
        right = 0
        for start in range(0, 40, 4):
            now = [float(start)]
            with mock.patch.object(camera_server.time, "time", lambda: now[0]):
                cam = camera_server.SimCam(mock.Mock(), 0)
                cam.close()
                c, last = DirectionCheck(), None
                while not c.done:
                    cam.head = list(c.step(DT))
                    now[0] += DT
                    if c.ask is not None:
                        new = cam.grey()
                        c.answer(c.ask, [(0, 0)] if last is None else picture_shift(last, new))
                        last = new
            if c.shift is not None:
                np.testing.assert_allclose(c.shift, USUAL, atol=0.3)
                right += 1
        self.assertGreaterEqual(right, 8)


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
