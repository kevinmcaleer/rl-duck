"""Run several duck skills and switch between them from the Xbox controller.

Skills: walk, posture (crouch / stand tall with neck and head), sit, get up.

    cd ~/Open_Duck_Mini_Runtime/scripts
    python ~/rl-duck/runtime/skills/skills.py \
        --walk ~/walk_m1.onnx --posture ~/posture_m2.onnx \
        --sit ~/sit_m3.onnx --getup ~/getup_m4b.onnx -p 32 --cutoff_frequency 40

Controls
    RB            switch walk <-> posture (the duck pauses for a moment)
    Walk          as before: left stick walks, right stick turns,
                  Y toggles head mode, LB faster gait, d-pad up/down gait frequency
    Posture       d-pad up / down: taller / lower (hold to keep going)
                  left stick: head pitch (up/down) and yaw (left/right)
                  right stick: neck pitch (up/down) and head roll (left/right)
    LB in posture sit down (needs --sit)
    LB when sitting get up (needs --getup), then back to posture
    Auto get-up   with --getup, if the duck lies tilted more than ~65 degrees
                  for half a second while walking or in posture, it runs the
                  get-up policy and then goes back to what it was doing.
                  With --rollover too, if it landed on its back (IMU accel x
                  pointing up) it rolls over first, then gets up
    A pause, B sound, X projector, triggers antennas, as before

It reuses RLWalk from v2_rl_walk_mujoco.py for the hardware, the IMU, the
observation and the gamepad, and only changes which policy runs and what goes
into the 7-number command:
    walk     [vx, vy, yaw, neck, head_pitch, head_yaw, head_roll]
    posture  [height, 0, 0, neck, head_pitch, head_yaw, head_roll]
             height -1 (crouch) .. 0 (normal) .. +1 (tall); gait phase fixed (1, 0)
    sit, getup [0, 0, 0, 0, 0, 0, 0]; gait phase fixed (1, 0)

Sit and get-up were trained with an action scale of 1.0 (walk and posture
0.25), and every policy but the walk was trained with its targets limited to
servo speed (5.24 rad/s), so the same limit is applied here.
"""

import argparse
import os
import sys
import time

import numpy as np

RUNTIME = os.environ.get("DUCK_RUNTIME", os.path.expanduser("~/Open_Duck_Mini_Runtime"))
SCRIPTS = os.path.join(RUNTIME, "scripts")
sys.path.insert(0, SCRIPTS)
os.chdir(SCRIPTS)  # the walk script loads its files relative to scripts/

from mini_bdx_runtime.onnx_infer import OnnxInfer  # noqa: E402
from mini_bdx_runtime.rl_utils import make_action_dict  # noqa: E402
from v2_rl_walk_mujoco import HOME_DIR, RLWalk  # noqa: E402

HEIGHT_RATE = 1.0  # height command units per second while the d-pad is held
SWITCH_PAUSE = 0.3  # s of holding still when switching skill
ACTION_SCALE = {"sit": 1.0, "getup": 1.0, "rollover": 1.0}  # others use --action_scale
MAX_MOTOR_VELOCITY = 5.24  # rad/s, the training limit for posture, sit, get-up
FALL_UPRIGHTNESS = 0.4  # accel z / |accel| below this counts as fallen (~66 deg)
FALL_SECONDS = 0.5
ON_BACK = 0.7  # accel x / |accel| above this: lying on its back (forward axis up)
ROLLED = 0.3  # roll-over is done once below this for ROLLED_SECONDS
ROLLED_SECONDS = 0.5
UP_UPRIGHTNESS = 0.95  # get-up is done once above this ...
UP_SECONDS = 1.0  # ... for this long
GETUP_MIN_SECONDS = 2.0  # and has run at least this long


class Skills(RLWalk):
    def __init__(
        self, walk_onnx, posture_onnx=None, sit_onnx=None, getup_onnx=None, rollover_onnx=None,
        **kwargs,
    ):
        super().__init__(walk_onnx, commands=True, **kwargs)
        self.policies = {"walk": self.policy}
        for name, path in (
            ("posture", posture_onnx),
            ("sit", sit_onnx),
            ("getup", getup_onnx),
            ("rollover", rollover_onnx),
        ):
            if path:
                self.policies[name] = OnnxInfer(path, awd=True)
        self.base_action_scale = self.action_scale
        self.skill = "walk"
        self.height = 0.0
        self.walk_head_mode = False
        self.policy_targets = None  # servo-speed limiting, None = off (walk)
        self.after_getup = "walk"
        self.fallen_for = 0.0
        self.up_for = 0.0
        self.skill_started = time.time()

    def switch_skill(self, new=None):
        """Change skill. With no name, RB's cycle: walk <-> posture."""
        if new is None:
            new = "posture" if self.skill == "walk" and "posture" in self.policies else "walk"
        pad = self.xbox_controller
        if new == "posture" and self.skill == "walk":
            # Posture uses the head-mode stick mapping for the head.
            self.walk_head_mode = pad.head_control_mode
            pad.head_control_mode = True
            self.height = 0.0
        elif new == "walk":
            pad.head_control_mode = self.walk_head_mode
        self.skill = new
        self.policy = self.policies[new]
        self.action_scale = ACTION_SCALE.get(new, self.base_action_scale)
        # A fresh action history: each policy only knows its own.
        self.last_action = np.zeros(self.num_dofs)
        self.last_last_action = np.zeros(self.num_dofs)
        self.last_last_last_action = np.zeros(self.num_dofs)
        # Speed limiting starts from where the joints are now, as in training.
        self.policy_targets = None
        if new != "walk":
            pos = self.hwi.get_present_positions(ignore=["left_antenna", "right_antenna"])
            if pos is not None and len(pos) == self.num_dofs:
                self.policy_targets = np.array(pos, dtype=float)
                self.policy_targets[5:9] = self.init_pos[5:9]
        self.fallen_for = 0.0
        self.up_for = 0.0
        self.skill_started = time.time()
        print(f"Skill: {new}")
        time.sleep(SWITCH_PAUSE)

    def check_fall_and_rise(self, accel, dt):
        """Auto get-up: watch the IMU, switch to get-up and back. True if switched."""
        if "getup" not in self.policies:
            return False
        norm = np.linalg.norm(accel)
        if norm < 1e-3:
            return False
        upright = accel[2] / norm
        on_back = accel[0] / norm  # +1 when the forward axis points up
        if self.skill in ("walk", "posture"):
            self.fallen_for = self.fallen_for + dt if upright < FALL_UPRIGHTNESS else 0.0
            if self.fallen_for >= FALL_SECONDS:
                self.after_getup = self.skill
                if on_back > ON_BACK and "rollover" in self.policies:
                    print("Fall detected: on its back, rolling over")
                    self.switch_skill("rollover")
                else:
                    print("Fall detected")
                    self.switch_skill("getup")
                return True
        elif self.skill == "rollover":
            self.up_for = self.up_for + dt if on_back < ROLLED else 0.0
            if self.up_for >= ROLLED_SECONDS:
                print("Rolled over")
                self.switch_skill("getup")
                return True
        elif self.skill == "getup":
            self.up_for = self.up_for + dt if upright > UP_UPRIGHTNESS else 0.0
            ran = time.time() - self.skill_started
            if self.up_for >= UP_SECONDS and ran >= GETUP_MIN_SECONDS:
                print("Back on its feet")
                self.switch_skill(self.after_getup)
                return True
        return False

    def run(self):
        i = 0
        dt = 1 / self.control_freq
        try:
            print("Starting. RB: walk / posture. LB in posture: sit; LB again: get up.")
            start_t = time.time()
            while True:
                t = time.time()
                self.last_commands, self.buttons, left_trigger, right_trigger = (
                    self.xbox_controller.get_last_command()
                )
                b = self.buttons

                if b.RB.triggered and "posture" in self.policies and self.skill in ("walk", "posture"):
                    self.switch_skill()
                    continue
                if b.LB.triggered:
                    if self.skill == "posture" and "sit" in self.policies:
                        self.switch_skill("sit")
                        continue
                    if self.skill == "sit" and "getup" in self.policies:
                        self.after_getup = "posture" if "posture" in self.policies else "walk"
                        self.switch_skill("getup")
                        continue

                if self.skill == "walk":
                    if b.dpad_up.triggered:
                        self.phase_frequency_factor_offset += 0.05
                    if b.dpad_down.triggered:
                        self.phase_frequency_factor_offset -= 0.05
                    self.phase_frequency_factor = 1.3 if b.LB.is_pressed else 1.0
                elif self.skill == "posture":
                    if b.dpad_up.is_pressed:
                        self.height = min(1.0, self.height + HEIGHT_RATE * dt)
                    if b.dpad_down.is_pressed:
                        self.height = max(-1.0, self.height - HEIGHT_RATE * dt)

                if b.X.triggered and self.duck_config.projector:
                    self.projector.switch()
                if b.B.triggered and self.duck_config.speaker:
                    self.sounds.play_random_sound()
                if self.duck_config.antennas:
                    self.antennas.set_position_left(right_trigger)
                    self.antennas.set_position_right(left_trigger)
                if b.A.triggered:
                    self.paused = not self.paused
                    print("PAUSE" if self.paused else "UNPAUSE")

                if self.paused:
                    time.sleep(0.1)
                    continue

                commands = np.array(self.last_commands, dtype=float)
                if self.skill == "posture":
                    commands[0:3] = [self.height, 0.0, 0.0]
                elif self.skill in ("sit", "getup", "rollover"):
                    commands[:] = 0.0
                self.last_commands = commands

                if self.skill != "walk":
                    self.imitation_phase = np.array([1.0, 0.0])
                obs = self.get_obs()
                if obs is None:
                    continue
                if self.check_fall_and_rise(obs[3:6], dt):
                    continue
                if self.skill == "walk":  # same order as v2_rl_walk_mujoco.py
                    self.imitation_i += (
                        self.phase_frequency_factor + self.phase_frequency_factor_offset
                    )
                    self.imitation_i %= self.PRM.nb_steps_in_period
                    a = self.imitation_i / self.PRM.nb_steps_in_period * 2 * np.pi
                    self.imitation_phase = np.array([np.cos(a), np.sin(a)])
                if self.save_obs:
                    self.saved_obs.append(obs)

                action = self.policy.infer(obs)
                self.last_last_last_action = self.last_last_action.copy()
                self.last_last_action = self.last_action.copy()
                self.last_action = action.copy()

                self.motor_targets = self.init_pos + action * self.action_scale
                if self.policy_targets is not None:
                    step = MAX_MOTOR_VELOCITY * dt
                    self.motor_targets = np.clip(
                        self.motor_targets, self.policy_targets - step, self.policy_targets + step
                    )
                    self.policy_targets = self.motor_targets.copy()
                if self.action_filter is not None:
                    self.action_filter.push(self.motor_targets)
                    filtered = self.action_filter.get_filtered_action()
                    if time.time() - start_t > 1:
                        self.motor_targets = filtered
                self.prev_motor_targets = self.motor_targets.copy()
                self.motor_targets[5:9] = commands[3:] + self.motor_targets[5:9]

                self.hwi.set_position_all(
                    make_action_dict(self.motor_targets, list(self.hwi.joints.keys()))
                )
                i += 1
                if i % 50 == 0 and self.skill == "posture":
                    print(f"height {self.height:+.2f}", end="\r")

                took = time.time() - t
                if took > dt:
                    print("Policy control budget exceeded by", round(took - dt, 3))
                time.sleep(max(0, dt - took))
        except KeyboardInterrupt:
            if self.duck_config.antennas:
                self.antennas.stop()
            if self.duck_config.eyes:
                self.eyes.stop()
            if self.duck_config.projector:
                self.projector.stop()
            self.feet_contacts.stop()
        if self.save_obs:
            import pickle

            pickle.dump(self.saved_obs, open("robot_saved_obs.pkl", "wb"))
        print("TURNING OFF")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--walk", required=True, help="walk ONNX")
    p.add_argument("--posture", default=None, help="posture ONNX (crouch / stand tall)")
    p.add_argument("--sit", default=None, help="sit ONNX")
    p.add_argument("--getup", default=None, help="get-up ONNX (also turns on auto get-up)")
    p.add_argument("--rollover", default=None, help="roll-over ONNX (used when it lands on its back)")
    p.add_argument("--duck_config_path", default=f"{HOME_DIR}/duck_config.json")
    p.add_argument("-a", "--action_scale", type=float, default=0.25)
    p.add_argument("-p", type=int, default=30)
    p.add_argument("-i", type=int, default=0)
    p.add_argument("-d", type=int, default=0)
    p.add_argument("-c", "--control_freq", type=int, default=50)
    p.add_argument("--pitch_bias", type=float, default=0, help="deg")
    p.add_argument("--cutoff_frequency", type=float, default=None)
    p.add_argument("--save_obs", action="store_true")
    a = p.parse_args()
    Skills(
        a.walk,
        a.posture,
        a.sit,
        a.getup,
        a.rollover,
        duck_config_path=a.duck_config_path,
        action_scale=a.action_scale,
        pid=[a.p, a.i, a.d],
        control_freq=a.control_freq,
        pitch_bias=a.pitch_bias,
        save_obs=a.save_obs,
        cutoff_frequency=a.cutoff_frequency,
    ).run()


if __name__ == "__main__":
    main()
