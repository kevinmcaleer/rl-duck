"""Head aiming (page pad, nod, shake, face follow) and ear movements for skills.py."""
import math
import random
import time

import numpy as np

# rad, inside the ranges the walk and posture were trained with.
YAW_MAX = 0.5  # left (+) and right
UP_MAX, DOWN_MAX = 0.6, 0.6
ROLL_MAX = 0.4  # right ear down (+)
HEAD_SPEED = 1.5  # rad/s at most
# The camera's view in the upright picture (Camera Module 2, on its side), rad across and
# down. Only sets how far one step goes: the next picture corrects any error.
VIEW = (math.radians(48), math.radians(62))
FOLLOW_GAIN = 0.45  # part of the way to the face per search (5 a second)
FOLLOW_DEAD = 0.05  # rad: near enough to the middle, hold still
FACE_LOST = 4.0  # s without a face before the head drifts back to the middle
GESTURE_SECONDS = 1.8


class HeadControl:
    """yaw (+ left), pitch (+ up), roll in rad. step() once per control step."""

    def __init__(self):
        self.pos = np.zeros(3)
        self.target = np.zeros(3)
        self.gesture = None  # (name, start)
        self.seen = 0
        self.face_time = 0.0

    @staticmethod
    def limit(v):
        return np.array([np.clip(v[0], -YAW_MAX, YAW_MAX), np.clip(v[1], -DOWN_MAX, UP_MAX),
                         np.clip(v[2], -ROLL_MAX, ROLL_MAX)])

    def aim(self, v):
        """From the page: yaw, pitch, roll, each -1..1."""
        self.gesture = None
        self.target = self.limit([v[0] * YAW_MAX, v[1] * (UP_MAX if v[1] > 0 else DOWN_MAX), v[2] * ROLL_MAX])

    def play(self, name):
        self.gesture = (name, time.time())

    def follow(self, face, n):
        """Turn towards the face at (x, y), 0..1 in the picture. n counts the searches."""
        now = time.time()
        if n == self.seen:
            return
        self.seen = n
        if face is None:
            if now - self.face_time > FACE_LOST:
                self.target = self.target * 0.9
            return
        self.face_time = now
        # The camera is in the head, so how far the face is off-centre is how far to turn.
        off = np.array([(0.5 - face[0]) * VIEW[0], (0.5 - face[1]) * VIEW[1]])
        off[np.abs(off) < FOLLOW_DEAD] = 0.0
        self.target = self.limit([self.pos[0] + FOLLOW_GAIN * off[0], self.pos[1] + FOLLOW_GAIN * off[1],
                                  self.target[2]])

    def step(self, dt):
        """Ease towards the target; returns the policy's [neck, head pitch, head yaw, head roll]."""
        move = (self.target - self.pos) * min(1.0, dt * 8)
        self.pos = self.pos + np.clip(move, -HEAD_SPEED * dt, HEAD_SPEED * dt)
        out = self.pos.copy()
        if self.gesture is not None:
            name, t0 = self.gesture
            u = time.time() - t0
            if u >= GESTURE_SECONDS:
                self.gesture = None
            else:
                swing = math.sin(u * 2 * math.pi * 1.4) * min(1.0, u / 0.3, (GESTURE_SECONDS - u) / 0.3)
                out[1 if name == "nod" else 0] += (0.22 if name == "nod" else 0.35) * swing
                out = self.limit(out)
        # Head pitch + looks up; head roll + puts the left ear down (checked in test_head_ears.py).
        return np.array([0.0, out[1], out[0], -out[2]])

    def state(self):
        p = self.target
        return [float(p[0] / YAW_MAX), float(p[1] / (UP_MAX if p[1] > 0 else DOWN_MAX)), float(p[2] / ROLL_MAX)]


class EarMoves:
    """Little ear flicks now and then while on, still in between so the servos can rest."""

    def __init__(self):
        self.on = False
        self.moves = []  # (start, length, left, right, swings)
        self.next = 0.0
        self.pos = (0.0, 0.0)

    def toggle(self):
        self.on = not self.on
        if self.on:
            self.wiggle()
        else:
            self.moves = []

    def wiggle(self):
        self.moves = [(time.time(), 1.2, 0.6, 0.6, 3)]
        self.next = time.time() + 3.0

    def step(self):
        """(left, right) ear position, 0..1, or None when the ears are left alone."""
        now = time.time()
        if self.on and now >= self.next:
            l, r = random.choice(((0.5, 0.0), (0.0, 0.5), (0.5, 0.5), (0.3, 0.6)))
            self.moves.append((now, random.uniform(0.35, 0.8), l, r, random.choice((1, 1, 2))))
            self.next = now + random.uniform(1.5, 5.0)
        self.moves = [m for m in self.moves if now - m[0] < m[1]]
        left = right = 0.0
        for start, length, l, r, swings in self.moves:
            k = math.sin(math.pi * swings * (now - start) / length) ** 2
            left, right = max(left, l * k), max(right, r * k)
        self.pos = (left, right)
        return self.pos if self.on or self.moves else None

    def state(self):
        return {"on": self.on, "left": round(self.pos[0], 2), "right": round(self.pos[1], 2)}
