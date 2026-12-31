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
# down. camera_server.py works out the real one from the lens where it can.
VIEW = (math.radians(48), math.radians(62))
FOLLOW_GAIN = 0.4  # part of the way to the face per search (5 a second at best)
FOLLOW_SPEED = 0.8  # rad/s at most while following: calmer than the head pad
FOLLOW_EASE = 4.0  # 1/s, how briskly it closes in (the head pad uses 8)
SAG_TIME = 0.7  # s: how fast it learns the gap between where the servos are told to go and stop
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
        self.past = collections.deque(maxlen=150)  # (time, yaw, pitch) of the real head, the last 3 s
        self.sag = np.zeros(2)  # told minus real yaw and pitch once settled
        self.following = False
        self.view = VIEW
        self.ways = np.eye(2)  # which way the picture moves with yaw and pitch, see directions()
        self.checked = False  # ways was measured on this duck
        self.check = None  # DirectionCheck while it runs

    def load(self, rotate, path=VIEW_FILE):
        """Use what an earlier DirectionCheck measured, if the picture is still turned the same way."""
        try:
            with open(path) as f:
                d = json.load(f)
            ways = directions(d["shift"])
            if d["rotate"] == rotate and ways is not None:
                self.ways, self.checked = ways, True
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def save(self, rotate, path=VIEW_FILE):
        with open(path, "w") as f:
            json.dump({"rotate": rotate, "shift": (self.ways / np.array(VIEW)[:, None]).tolist()}, f)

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
        self.following = False
        self.check = None
        self.gesture = None
        self.target = self.limit([v[0] * YAW_MAX, v[1] * (UP_MAX if v[1] > 0 else DOWN_MAX), v[2] * ROLL_MAX])

    def play(self, name):
        self.gesture = (name, time.time())

    def follow(self, face, n, at=None):
        """Turn towards the face at (x, y), 0..1 in the picture taken at time `at`. n counts the searches."""
        now = time.time()
        self.following = True
        if n == self.seen:
            return
        self.seen = n
        if face is None:
            if now - self.face_time > FACE_LOST:
                self.target = self.target * 0.9
            return
        self.face_time = now
        # The head turn that would bring the face to the middle, counted from where the head
        # really was in that picture. The servos trail their orders and the picture is old, so
        # counting from the orders, or from now, makes it swing past.
        off = self.ways.T @ [(0.5 - face[0]) * self.view[0], (0.5 - face[1]) * self.view[1]]
        off[np.abs(off) < FOLLOW_DEAD] = 0.0
        aim = self.was(now if at is None else at) + off + self.sag
        self.target = self.limit([*(self.pos[:2] + FOLLOW_GAIN * (aim - self.pos[:2])), self.target[2]])

    def step(self, dt, joints=None):
        """Ease towards the target; returns the policy's [neck, head pitch, head yaw, head roll].

        joints: yaw and pitch the head servos report (None: take it that they do as told).
        """
        joints = self.pos[:2].copy() if joints is None else np.asarray(joints, dtype=float)
        now = time.time()
        if self.gesture is None and np.all(np.abs(self.target - self.pos)[:2] < 0.03):
            before = self.was(now - 0.2)
            if np.all(np.abs(joints - before) < 0.02):  # stopped: what's left is sag
                self.sag += (self.pos[:2] - joints - self.sag) * min(1.0, dt / SAG_TIME)
        self.past.append((now, joints[0], joints[1]))
        if self.check is not None:
            self.gesture = None
            self.target = np.array([*self.check.step(dt, joints), 0.0])
        ease, top = (FOLLOW_EASE, FOLLOW_SPEED) if self.following else (8.0, HEAD_SPEED)
        move = (self.target - self.pos) * min(1.0, dt * ease)
        self.pos = self.pos + np.clip(move, -top * dt, top * dt)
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


def directions(shift):
    """Which way the picture moves as a matrix of -1, 0, 1 (rows right, down; columns yaw, pitch), or None.

    Only the directions are kept from the check: how far it moves is known better from the lens,
    and a duck that sways or a head that sticks spoils the measured amount.
    """
    m = np.asarray(shift, dtype=float) * np.array(VIEW)[:, None]
    if m.shape != (2, 2) or not np.all(np.isfinite(m)):
        return None
    main = np.abs(m).argmax(axis=0)
    size, other = np.abs(m)[main, [0, 1]], np.abs(m)[1 - main, [0, 1]]
    if main[0] == main[1] or np.any(size < 0.3) or np.any(size < 1.3 * other):
        return None
    out = np.zeros((2, 2))
    out[main, [0, 1]] = np.sign(m[main, [0, 1]])
    return out


class DirectionCheck:
    """Turns the head a little each way and sees which way the picture moves.

    Face follow then steers by what this duck's head and camera really do, whatever
    way round the servos and the camera are fitted. step() gives the head aim;
    What counts is how far the servos say the head turned, not how far it was told to.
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
        self.joints = []  # the head's real yaw and pitch at each picture
        self.now = self.before = np.zeros(2)
        self.done = False
        self.shift = None  # the answer (widths right and heights down per rad), None if it couldn't tell

    def step(self, dt, joints=None):
        self.t += dt
        self.now = np.array(self.POSES[self.i] if joints is None else joints, dtype=float)
        self.before = self.before + (self.now - self.before) * min(1.0, dt / 0.1)
        if not self.done:
            still = np.all(np.abs(self.now - self.before) < 0.01)
            if self.ask is None and self.t >= self.SETTLE and (still or self.t > 2.0):
                self.ask = self.i
            elif self.t > self.SETTLE + self.PATIENCE:
                self.done = True
        return self.POSES[self.i]

    def answer(self, i, moved):
        if self.done or i != self.ask:
            return
        self.joints.append(self.now)
        if i:
            self.moved.append(moved)
        if i + 1 < len(self.POSES):
            self.i, self.t, self.ask = i + 1, 0.0, None
            return
        self.done = True
        # Four moves each way, each with a few guesses (the room, somebody walking about).
        # The room's is the one that keeps coming back in step with the head.
        told, turned = np.diff(self.POSES, axis=0), np.diff(self.joints, axis=0)
        shift, agree = np.zeros((2, 2)), True
        for k in range(2):
            each = [np.array(m, dtype=float).reshape(-1, 2) / t[k]
                    for m, t, o in zip(self.moved, turned, told) if o[k] and t[k] / o[k] > 0.3]
            best = (0, 0)
            if len(each) < 3:  # the head didn't move
                agree = False
                break
            for guess in np.concatenate(each):
                far = [np.linalg.norm((e - guess) * VIEW, axis=1) for e in each]
                near = [e[f.argmin()] for e, f in zip(each, far) if f.min() < 0.3]
                score = (len(near), -sum(int(f.argmin()) for f in far if f.min() < 0.3))
                if score > best:
                    best, shift[:, k] = score, np.mean(near, axis=0)
            agree = agree and best[0] >= 3
        if agree and directions(shift) is not None:
            self.shift = shift
        elif self.tries < self.TRIES:
            self.tries += 1
            self.i, self.t, self.ask, self.moved, self.joints, self.done = 0, 0.0, None, [], [], False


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
