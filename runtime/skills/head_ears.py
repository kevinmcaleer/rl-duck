"""Head aiming (page pad, nod, shake, face follow) and ear movements for skills.py."""
import collections
import json
import math
import os
import random
import time

import numpy as np

# rad, inside the ranges the walk and posture were trained with.
YAW_MAX = 0.5  # left (+) and right
UP_MAX, DOWN_MAX = 0.6, 0.6
ROLL_MAX = 0.4  # right ear down (+)
HEAD_SPEED = 1.5  # rad/s at most
# The camera's view in the upright picture (Camera Module 2, on its side), rad across and
# down. Only used until DirectionCheck has measured what the picture really does.
VIEW = (math.radians(48), math.radians(62))
FOLLOW_GAIN = 0.4  # part of the way to the face per search (5 a second at best)
HEAD_LAG = 0.15  # s the servos trail the command: a picture shows where the head was, not is
FOLLOW_DEAD = 0.05  # rad: near enough to the middle, hold still
FACE_LOST = 4.0  # s without a face before the head drifts back to the middle
GESTURE_SECONDS = 1.8
VIEW_FILE = os.path.expanduser("~/duck_face_follow.json")  # what DirectionCheck measured


class HeadControl:
    """yaw (+ left), pitch (+ up), roll in rad. step() once per control step."""

    def __init__(self):
        self.pos = np.zeros(3)
        self.target = np.zeros(3)
        self.gesture = None  # (name, start)
        self.seen = 0
        self.face_time = 0.0
        self.past = collections.deque(maxlen=150)  # (time, yaw, pitch) sent, the last 3 s
        # How far the picture's contents move (widths right, heights down) per rad of yaw and pitch.
        self.shift = np.diag([1 / VIEW[0], 1 / VIEW[1]])
        self.checked = False  # shift was measured on this duck
        self.check = None  # DirectionCheck while it runs

    def load(self, rotate, path=VIEW_FILE):
        """Use what an earlier DirectionCheck measured, if the picture is still turned the same way."""
        try:
            with open(path) as f:
                d = json.load(f)
            if d["rotate"] == rotate and usable(np.array(d["shift"], dtype=float)):
                self.shift, self.checked = np.array(d["shift"], dtype=float), True
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def save(self, rotate, path=VIEW_FILE):
        with open(path, "w") as f:
            json.dump({"rotate": rotate, "shift": self.shift.tolist()}, f)

    def was(self, t):
        """Yaw and pitch the head had at time t."""
        for at, yaw, pitch in reversed(self.past):
            if at <= t:
                return np.array([yaw, pitch])
        return self.pos[:2].copy()

    @staticmethod
    def limit(v):
        return np.array([np.clip(v[0], -YAW_MAX, YAW_MAX), np.clip(v[1], -DOWN_MAX, UP_MAX),
                         np.clip(v[2], -ROLL_MAX, ROLL_MAX)])

    def aim(self, v):
        """From the page: yaw, pitch, roll, each -1..1."""
        self.check = None
        self.gesture = None
        self.target = self.limit([v[0] * YAW_MAX, v[1] * (UP_MAX if v[1] > 0 else DOWN_MAX), v[2] * ROLL_MAX])

    def play(self, name):
        self.gesture = (name, time.time())

    def follow(self, face, n, at=None):
        """Turn towards the face at (x, y), 0..1 in the picture taken at time `at`. n counts the searches."""
        now = time.time()
        if n == self.seen:
            return
        self.seen = n
        if face is None:
            if now - self.face_time > FACE_LOST:
                self.target = self.target * 0.9
            return
        self.face_time = now
        # The head turn that would bring the face to the middle, counted from where the head
        # was in that picture. (From where it is now, a slow picture makes it swing past.)
        off = np.linalg.solve(self.shift, [0.5 - face[0], 0.5 - face[1]])
        off[np.abs(off) < FOLLOW_DEAD] = 0.0
        aim = self.was((now if at is None else at) - HEAD_LAG) + off
        self.target = self.limit([*(self.pos[:2] + FOLLOW_GAIN * (aim - self.pos[:2])), self.target[2]])

    def step(self, dt):
        """Ease towards the target; returns the policy's [neck, head pitch, head yaw, head roll]."""
        if self.check is not None:
            self.gesture = None
            self.target = np.array([*self.check.step(dt), 0.0])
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
        self.past.append((time.time(), out[0], out[1]))
        # Head pitch + looks up; head roll + puts the left ear down (checked in test_head_ears.py).
        return np.array([0.0, out[1], out[0], -out[2]])

    def state(self):
        p = self.target
        return [float(p[0] / YAW_MAX), float(p[1] / (UP_MAX if p[1] > 0 else DOWN_MAX)), float(p[2] / ROLL_MAX)]


def usable(shift):
    """A picture shift per rad that a real camera could give: both ways seen, and not mixed up."""
    size = np.linalg.norm(shift, axis=0) * VIEW
    return bool(np.all(np.isfinite(shift)) and np.all((size > 0.4) & (size < 3.0))
                and abs(np.linalg.det(shift)) * VIEW[0] * VIEW[1] > 0.5 * size[0] * size[1])


class DirectionCheck:
    """Turns the head a little each way and sees which way the picture moves.

    Face follow then steers by what this duck's head and camera really do, whatever
    way round the servos and the camera are fitted. step() gives the head aim;
    `ask` is the number of the picture wanted next (None: none yet), and
    answer() takes how far the picture moved since the one before, likeliest guess first.
    """

    SIZE = 0.15  # rad
    POSES = np.array([(0, 0), (1, 0), (0, 0), (-1, 0), (0, 0), (0, 1), (0, 0), (0, -1), (0, 0)]) * SIZE
    SETTLE = 0.7  # s for the head to get there and stop
    TRIES = 3
    PATIENCE = 8.0  # s to wait for a picture (the camera may still be opening)

    def __init__(self):
        self.i, self.t, self.tries = 0, 0.0, 1
        self.ask = None
        self.moved = []
        self.done = False
        self.shift = None  # the answer, None if it couldn't tell

    def step(self, dt):
        self.t += dt
        if not self.done:
            if self.ask is None and self.t >= self.SETTLE:
                self.ask = self.i
            elif self.t > self.SETTLE + self.PATIENCE:
                self.done = True
        return self.POSES[self.i]

    def answer(self, i, moved):
        if self.done or i != self.ask:
            return
        if i:
            self.moved.append(moved)
        if i + 1 < len(self.POSES):
            self.i, self.t, self.ask = i + 1, 0.0, None
            return
        self.done = True
        # Four moves each way, each with a few guesses (the room, somebody walking about).
        # The room's is the one that keeps coming back in step with the head.
        turned = np.diff(self.POSES, axis=0)
        shift, agree = np.zeros((2, 2)), True
        for k in range(2):
            each = [np.array(m, dtype=float).reshape(-1, 2) / t[k] for m, t in zip(self.moved, turned) if t[k]]
            best = (0, 0)
            for guess in np.concatenate(each):
                far = [np.linalg.norm((e - guess) * VIEW, axis=1) for e in each]
                near = [e[f.argmin()] for e, f in zip(each, far) if f.min() < 0.3]
                score = (len(near), -sum(int(f.argmin()) for f in far if f.min() < 0.3))
                if score > best:
                    best, shift[:, k] = score, np.mean(near, axis=0)
            agree = agree and best[0] >= 3
        if agree and usable(shift):
            self.shift = shift
        elif self.tries < self.TRIES:
            self.tries += 1
            self.i, self.t, self.ask, self.moved, self.done = 0, 0.0, None, [], False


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
