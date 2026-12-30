"""Same as the runtime's buttons.py."""
import time


class Button:
    def __init__(self):
        self.last_pressed_time = time.time()
        self.timeout = 0.2
        self.is_pressed = False
        self.triggered = False
        self.released = True

    def update(self, value):
        if self.is_pressed and not value:
            self.released = True
        self.is_pressed = value
        if self.released and self.is_pressed and (time.time() - self.last_pressed_time > self.timeout):
            self.triggered = True
            self.last_pressed_time = time.time()
        else:
            self.triggered = False
        if self.is_pressed:
            self.released = False


class Buttons:
    def __init__(self):
        for n in ("A", "B", "X", "Y", "LB", "RB", "dpad_up", "dpad_down"):
            setattr(self, n, Button())

    def update(self, A, B, X, Y, LB, RB, dpad_up, dpad_down):
        for n, v in zip(("A", "B", "X", "Y", "LB", "RB", "dpad_up", "dpad_down"),
                        (A, B, X, Y, LB, RB, dpad_up, dpad_down)):
            getattr(self, n).update(v)
