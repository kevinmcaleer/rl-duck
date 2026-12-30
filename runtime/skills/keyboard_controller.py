"""Drive the duck from the terminal (over SSH) when no Xbox pad is attached.

A drop-in for the runtime's XBoxController: same get_last_command() return
value (commands, Buttons, left trigger, right trigger) and the same
head_control_mode flag, so skills.py and RLWalk use it unchanged.

A terminal only sends key presses, never releases, so:
  - stick keys are latched: each press steps the value, s sets all back to 0
  - button keys count as held for HOLD seconds after each press (key
    repeat keeps them held), which is enough for one "triggered"
  - z / c toggle a trigger fully on or off, j pulls both for a moment

Keys
  w s         walk: faster forward / backward (each press steps the speed)
  a d         walk: turn left / right
  q e         walk: step sideways left / right
  enter or 0  stop: every stick back to 0
  arrows      walk: as w s a d;  head mode (posture, look-at): up/down head
              pitch, left/right head yaw
  [ ]         walk: step sideways left/right;  head mode: head roll
  i k         neck up / down (head mode)
  space       A (pause / unpause)
  b x y       B, X, Y
  r           RB (walk <-> posture)
  l           LB (sit / get up from sitting; faster gait while walking)
  + -         d-pad up / down (taller / lower in posture, gait frequency in walk)
  , .         d-pad left / right (IMU pitch trim)
  z c         left / right trigger on / off (one leg, antennas)
  j           both triggers for a moment (jump)
  g           get up now (rolls over first if it is on its back)
  1 2 3       stand / crouch / sit (needs --posture, and --sit for sit)
  o           eyes on / off
  n           eyes blinking on / off (b is the B button here)
  > <         eyes brighter / dimmer (+ and - are the d-pad here)
  h ?         show these keys
  Ctrl-C      stop and turn off
"""

import atexit
import os
import select
import sys
import termios
import threading
import time
import tty
from queue import Empty, Queue

import numpy as np

try:
    from mini_bdx_runtime.buttons import Buttons
except ImportError:  # lets the file be tried without the runtime installed
    Buttons = None

HOLD = 0.25  # s a button key counts as held after a press
STEP = 0.25  # stick units (-1..1) per arrow key press
JUMP_HOLD = 0.4  # s both triggers stay pulled after j
PITCH_TRIM_STEP_DEG = 0.5

# Same ranges as the Xbox controller (runtime/gamepad/xbox_controller.py).
X_RANGE = [-0.15, 0.15]
Y_RANGE = [-0.2, 0.2]
YAW_RANGE = [-1.0, 1.0]
NECK_PITCH_RANGE = [-0.34, 1.1]
HEAD_PITCH_RANGE = [-0.78, 0.3]
HEAD_YAW_RANGE = [-0.5, 0.5]
HEAD_ROLL_RANGE = [-0.5, 0.5]

ARROWS = {"\x1b[A": "up", "\x1b[B": "down", "\x1b[C": "right", "\x1b[D": "left",
          "\x1bOA": "up", "\x1bOB": "down", "\x1bOC": "right", "\x1bOD": "left"}
WASD = {"w": (0, 1), "s": (0, -1), "a": (2, 1), "d": (2, -1), "q": (1, 1), "e": (1, -1)}
BUTTON_KEYS = {" ": "A", "b": "B", "x": "X", "y": "Y", "r": "RB", "l": "LB",
               "+": "dpad_up", "=": "dpad_up", "-": "dpad_down", "_": "dpad_down"}


def _scale(v, rng):
    return v * abs(rng[1]) if v >= 0 else v * abs(rng[0])


def split_keys(data):
    """Split raw terminal input into keys, keeping arrow escape codes whole."""
    keys, i = [], 0
    while i < len(data):
        if data[i] == "\x1b" and data[i + 1:i + 2] in ("[", "O") and i + 2 < len(data):
            keys.append(data[i:i + 3])
            i += 3
        else:
            keys.append(data[i])
            i += 1
    return keys


class KeyboardController:
    def __init__(self, command_freq=20, only_head_control=False):
        if not sys.stdin.isatty():
            raise RuntimeError("Keyboard control needs a terminal: run it from an SSH session, not in the background")
        self.command_freq = command_freq
        self.head_control_mode = only_head_control
        self.only_head_control = only_head_control
        self.left_right = 0  # d-pad left/right, like the Xbox controller's
        self.imu = None  # set to the duck's Imu to trim pitch with , and .
        self.buttons = Buttons() if Buttons else None
        self.walk = np.zeros(3)  # forward, sideways (left +), turn (left +), -1..1
        self.head = np.zeros(4)  # neck, head pitch, head yaw (left +), head roll, -1..1
        self.triggers = [0.0, 0.0]
        self.jump_until = 0.0
        self.held_until = {}
        self.requests = []
        self.keys = Queue()
        self._last_mode = self.head_control_mode

        self.fd = sys.stdin.fileno()
        self.saved_tty = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)  # keys arrive at once, unechoed; Ctrl-C still works
        atexit.register(self.restore_terminal)
        threading.Thread(target=self._reader, daemon=True).start()
        print("Keyboard control (no Xbox pad). Press h for the keys.")
        print(__doc__.split("Keys\n", 1)[1].rstrip())

    def restore_terminal(self):
        try:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved_tty)
        except Exception:
            pass

    def _reader(self):
        while True:
            r, _, _ = select.select([self.fd], [], [], 0.1)
            if not r:
                continue
            data = os.read(self.fd, 64)
            if not data:  # terminal gone: stop moving and pause
                print("Terminal closed: stopping and pausing")
                self.keys.put("0")
                self.keys.put("PAUSE")
                return
            for k in split_keys(data.decode(errors="ignore")):
                self.keys.put(k)

    def take_request(self):
        """One-off actions that have no Xbox button ("getup", "pause"), or None."""
        return self.requests.pop(0) if self.requests else None

    def _key(self, k):
        now = time.time()
        arrow = ARROWS.get(k)
        if arrow:
            if self.head_control_mode:
                i, d = {"up": (1, 1), "down": (1, -1), "left": (2, 1), "right": (2, -1)}[arrow]
                self.head[i] = np.clip(self.head[i] + d * STEP, -1, 1)
            else:
                i, d = {"up": (0, 1), "down": (0, -1), "left": (2, 1), "right": (2, -1)}[arrow]
                self.walk[i] = np.clip(self.walk[i] + d * STEP, -1, 1)
            self._show()
        elif k in WASD:
            if self.head_control_mode:
                print("w s a d q e only work in the walk (r goes back to it)")
            else:
                i, d = WASD[k]
                self.walk[i] = np.clip(self.walk[i] + d * STEP, -1, 1)
                self._show()
        elif k in ("[", "]"):
            d = 1 if k == "[" else -1
            if self.head_control_mode:
                self.head[3] = np.clip(self.head[3] + d * STEP, -1, 1)
            else:
                self.walk[1] = np.clip(self.walk[1] + d * STEP, -1, 1)
            self._show()
        elif k in ("i", "k"):
            self.head[0] = np.clip(self.head[0] + (STEP if k == "i" else -STEP), -1, 1)
            self._show()
        elif k in ("\n", "\r", "0"):
            self.walk[:] = 0
            self.head[:] = 0
            print("Stop: sticks at 0")
        elif k in BUTTON_KEYS:
            name = BUTTON_KEYS[k]
            if name == "Y" and now >= self.held_until.get("Y", 0) and not self.only_head_control:
                self.head_control_mode = not self.head_control_mode
                print("Head mode" if self.head_control_mode else "Walk mode")
            self.held_until[name] = now + HOLD
        elif k in ("z", "c"):
            side = 0 if k == "z" else 1
            self.triggers[side] = 0.0 if self.triggers[side] else 1.0
            print(f"{'Left' if side == 0 else 'Right'} trigger {'on' if self.triggers[side] else 'off'}")
        elif k == "j":
            self.jump_until = now + JUMP_HOLD
        elif k in (",", "."):
            x = 1 if k == "." else -1
            if self.imu is not None and hasattr(self.imu, "set_pitch_bias"):
                self.imu.set_pitch_bias(self.imu.pitch_bias_deg + x * PITCH_TRIM_STEP_DEG)
                print(f"[IMU] pitch bias {self.imu.pitch_bias_deg:+.1f} deg "
                      f"(run with --pitch_bias {self.imu.pitch_bias_deg:g} to keep it)")
            else:
                print("Pitch trim needs the BNO085 IMU module (runtime/bno085)")
        elif k == "g":
            self.requests.append("getup")
        elif k in ("o", "n", ">", "<"):
            self.requests.append({"o": "eyes", "n": "eyes_blink", ">": "eyes_up", "<": "eyes_down"}[k])
        elif k in ("1", "2", "3"):
            self.requests.append({"1": "stand", "2": "crouch", "3": "sit"}[k])
        elif k == "PAUSE":
            self.requests.append("pause")
        elif k in ("h", "?"):
            print(__doc__.split("Keys\n", 1)[1].rstrip())

    def _show(self):
        if self.head_control_mode:
            print("head  neck {:+.2f} pitch {:+.2f} yaw {:+.2f} roll {:+.2f}".format(*self.head))
        else:
            print("walk  forward {:+.2f} sideways {:+.2f} turn {:+.2f}".format(*self.walk))

    def commands(self):
        c = [0.0] * 7
        if self.head_control_mode:
            c[3] = _scale(self.head[0], NECK_PITCH_RANGE)
            # Same (odd) sign use as the Xbox controller, so the keys move
            # the head the way the sticks do.
            c[4] = self.head[1] * abs(HEAD_PITCH_RANGE[0] if self.head[1] >= 0 else HEAD_PITCH_RANGE[1])
            c[5] = self.head[2] * abs(HEAD_YAW_RANGE[0] if self.head[2] >= 0 else HEAD_YAW_RANGE[1])
            c[6] = self.head[3] * abs(HEAD_ROLL_RANGE[0] if self.head[3] >= 0 else HEAD_ROLL_RANGE[1])
        else:
            c[0] = _scale(self.walk[0], X_RANGE)
            c[1] = _scale(self.walk[1], Y_RANGE)
            c[2] = _scale(self.walk[2], YAW_RANGE)
        return np.around(c, 3)

    def get_last_command(self):
        if self.head_control_mode != self._last_mode:
            # Changing between walk and head mode (Y, or RB to posture and
            # back): start from still, so the duck doesn't walk off with
            # speeds set before.
            self._last_mode = self.head_control_mode
            self.walk[:] = 0
            self.head[:] = 0
        while True:
            try:
                self._key(self.keys.get_nowait())
            except Empty:
                break
        now = time.time()
        held = {n: now < t for n, t in self.held_until.items()}
        lt, rt = self.triggers
        if now < self.jump_until:
            lt = rt = 1.0
        if self.buttons is not None:
            self.buttons.update(
                held.get("A", False), held.get("B", False), held.get("X", False),
                held.get("Y", False), held.get("LB", False), held.get("RB", False),
                held.get("dpad_up", False), held.get("dpad_down", False),
            )
        return self.commands(), self.buttons, lt, rt


def have_joystick():
    """True if pygame can see a gamepad."""
    try:
        import pygame

        pygame.init()
        pygame.joystick.init()
        return pygame.joystick.get_count() > 0
    except Exception:
        return False
