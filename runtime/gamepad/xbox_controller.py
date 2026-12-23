import pygame
from threading import Thread
from queue import Queue
import time
import os
import numpy as np
from mini_bdx_runtime.buttons import Buttons

# Button and axis numbers differ between Linux gamepad drivers.
#  "xpad":     the kernel's standard driver (USB, the Xbox wireless adapter,
#              and pads that report "Xbox 360 Controller"). Triggers are
#              axes 2 and 5, the right stick is axes 3 and 4.
#  "xpadneo":  the Bluetooth driver the upstream runtime was written for.
# Pick one with DUCK_PAD_LAYOUT=xpad|xpadneo, otherwise it is guessed from
# the controller's name.
LAYOUTS = {
    "xpad": dict(A=0, B=1, X=2, Y=3, LB=4, RB=5,
                 l_x=0, l_y=1, r_x=3, r_y=4, lt=2, rt=5),
    "xpadneo": dict(A=0, B=1, X=3, Y=4, LB=6, RB=7,
                    l_x=0, l_y=1, r_x=2, r_y=3, lt=5, rt=4),
}


def pick_layout(name):
    forced = os.environ.get("DUCK_PAD_LAYOUT")
    if forced:
        return forced
    n = name.lower()
    if "xbox 360" in n or "x-box 360" in n or "xinput" in n:
        return "xpad"
    return "xpadneo"


X_RANGE = [-0.15, 0.15]
Y_RANGE = [-0.2, 0.2]
YAW_RANGE = [-1.0, 1.0]

# rads
NECK_PITCH_RANGE = [-0.34, 1.1]
HEAD_PITCH_RANGE = [-0.78, 0.3]
HEAD_YAW_RANGE = [-0.5, 0.5]
HEAD_ROLL_RANGE = [-0.5, 0.5]


class XBoxController:
    def __init__(self, command_freq, only_head_control=False):
        self.command_freq = command_freq
        self.head_control_mode = only_head_control
        self.only_head_control = only_head_control

        self.last_commands = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.last_left_trigger = 0.0
        self.last_right_trigger = 0.0
        pygame.init()
        self.p1 = pygame.joystick.Joystick(0)
        self.p1.init()
        self.layout_name = pick_layout(self.p1.get_name())
        self.m = LAYOUTS[self.layout_name]
        print(
            f"Loaded joystick '{self.p1.get_name()}' with {self.p1.get_numaxes()} axes, "
            f"using the {self.layout_name} button layout (set DUCK_PAD_LAYOUT to change)."
        )
        self.cmd_queue = Queue(maxsize=1)

        self.A_pressed = False
        self.B_pressed = False
        self.X_pressed = False
        self.Y_pressed = False
        self.LB_pressed = False
        self.RB_pressed = False

        self.buttons = Buttons()

        Thread(target=self.commands_worker, daemon=True).start()

    def commands_worker(self):
        while True:
            self.cmd_queue.put(self.get_commands())
            time.sleep(1 / self.command_freq)

    def get_commands(self):
        last_commands = self.last_commands
        left_trigger = self.last_left_trigger
        right_trigger = self.last_right_trigger

        m = self.m
        l_x = -1 * self.p1.get_axis(m["l_x"])
        l_y = -1 * self.p1.get_axis(m["l_y"])
        r_x = -1 * self.p1.get_axis(m["r_x"])
        r_y = -1 * self.p1.get_axis(m["r_y"])

        right_trigger = np.around((self.p1.get_axis(m["rt"]) + 1) / 2, 3)
        left_trigger = np.around((self.p1.get_axis(m["lt"]) + 1) / 2, 3)

        if left_trigger < 0.1:
            left_trigger = 0
        if right_trigger < 0.1:
            right_trigger = 0

        if not self.head_control_mode:
            lin_vel_y = l_x
            lin_vel_x = l_y
            ang_vel = r_x
            if lin_vel_x >= 0:
                lin_vel_x *= np.abs(X_RANGE[1])
            else:
                lin_vel_x *= np.abs(X_RANGE[0])

            if lin_vel_y >= 0:
                lin_vel_y *= np.abs(Y_RANGE[1])
            else:
                lin_vel_y *= np.abs(Y_RANGE[0])

            if ang_vel >= 0:
                ang_vel *= np.abs(YAW_RANGE[1])
            else:
                ang_vel *= np.abs(YAW_RANGE[0])

            last_commands[0] = lin_vel_x
            last_commands[1] = lin_vel_y
            last_commands[2] = ang_vel
        else:
            last_commands[0] = 0.0
            last_commands[1] = 0.0
            last_commands[2] = 0.0
            # Right stick up/down: neck pitch (was always 0 upstream).
            neck_pitch = r_y
            if neck_pitch >= 0:
                neck_pitch *= np.abs(NECK_PITCH_RANGE[1])
            else:
                neck_pitch *= np.abs(NECK_PITCH_RANGE[0])
            last_commands[3] = neck_pitch

            head_yaw = l_x
            head_pitch = l_y
            head_roll = r_x

            if head_yaw >= 0:
                head_yaw *= np.abs(HEAD_YAW_RANGE[0])
            else:
                head_yaw *= np.abs(HEAD_YAW_RANGE[1])

            if head_pitch >= 0:
                head_pitch *= np.abs(HEAD_PITCH_RANGE[0])
            else:
                head_pitch *= np.abs(HEAD_PITCH_RANGE[1])

            if head_roll >= 0:
                head_roll *= np.abs(HEAD_ROLL_RANGE[0])
            else:
                head_roll *= np.abs(HEAD_ROLL_RANGE[1])

            last_commands[4] = head_pitch
            last_commands[5] = head_yaw
            last_commands[6] = head_roll

        for event in pygame.event.get():
            if event.type == pygame.JOYBUTTONDOWN:

                if self.p1.get_button(m["A"]):  # A button
                    self.A_pressed = True

                if self.p1.get_button(m["B"]):  # B button
                    self.B_pressed = True

                if self.p1.get_button(m["X"]):  # X button
                    self.X_pressed = True

                if self.p1.get_button(m["Y"]):  # Y button
                    self.Y_pressed = True
                    if not self.only_head_control:
                        self.head_control_mode = not self.head_control_mode
                        print("Head mode" if self.head_control_mode else "Walk mode")

                if self.p1.get_button(m["LB"]):  # LB button
                    self.LB_pressed = True

                if self.p1.get_button(m["RB"]):  # RB button
                    self.RB_pressed = True

            if event.type == pygame.JOYBUTTONUP:
                self.A_pressed = False
                self.B_pressed = False
                self.X_pressed = False
                self.Y_pressed = False
                self.LB_pressed = False
                self.RB_pressed = False

            # for i in range(10):
            #     if self.p1.get_button(i):
            #         print(f"Button {i} pressed")

        up_down = self.p1.get_hat(0)[1]
        # D-pad left/right (-1 / +1), read directly by runtime/skills (one-leg stand).
        self.left_right = self.p1.get_hat(0)[0]
        pygame.event.pump()  # process event queue

        return (
            np.around(last_commands, 3),
            self.A_pressed,
            self.B_pressed,
            self.X_pressed,
            self.Y_pressed,
            self.LB_pressed,
            self.RB_pressed,
            left_trigger,
            right_trigger,
            up_down,
        )

    def get_last_command(self):
        A_pressed = False
        B_pressed = False
        X_pressed = False
        Y_pressed = False
        LB_pressed = False
        RB_pressed = False
        up_down = 0
        try:
            (
                self.last_commands,
                A_pressed,
                B_pressed,
                X_pressed,
                Y_pressed,
                LB_pressed,
                RB_pressed,
                self.last_left_trigger,
                self.last_right_trigger,
                up_down,
            ) = self.cmd_queue.get(
                False
            )  # non blocking
        except Exception:
            pass

        self.buttons.update(
            A_pressed,
            B_pressed,
            X_pressed,
            Y_pressed,
            LB_pressed,
            RB_pressed,
            up_down == 1,
            up_down == -1,
        )

        return (
            self.last_commands,
            self.buttons,
            self.last_left_trigger,
            self.last_right_trigger,
        )

if __name__ == "__main__":
    controller = XBoxController(20)

    while True:
        print(controller.get_last_command())
        time.sleep(0.05)
