"""Stand-in for the runtime's v2_rl_walk_mujoco.py, for skills.py --sim.

No servos, IMU, GPIO or onnxruntime: the "servos" follow their targets at
servo speed, the IMU says upright unless the page's sim buttons knock the duck
over, and the policies are made up (sim/mini_bdx_runtime/onnx_infer.py). Good
for working on the web page and the controls away from the duck; nothing here
behaves like the real robot.
"""
import os
import time
from types import SimpleNamespace

import numpy as np

from mini_bdx_runtime.buttons import Buttons
from mini_bdx_runtime.onnx_infer import OnnxInfer

HOME_DIR = os.path.expanduser("~")
JOINTS = {
    "left_hip_yaw": 20, "left_hip_roll": 21, "left_hip_pitch": 22, "left_knee": 23, "left_ankle": 24,
    "neck_pitch": 30, "head_pitch": 31, "head_yaw": 32, "head_roll": 33,
    "right_hip_yaw": 10, "right_hip_roll": 11, "right_hip_pitch": 12, "right_knee": 13, "right_ankle": 14,
}
INIT_POS = {
    "left_hip_yaw": 0.002, "left_hip_roll": 0.053, "left_hip_pitch": -0.63, "left_knee": 1.368,
    "left_ankle": -0.784, "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0,
    "right_hip_yaw": -0.003, "right_hip_roll": -0.065, "right_hip_pitch": 0.635, "right_knee": 1.379,
    "right_ankle": -0.796,
}
SERVO_SPEED = 5.0  # rad/s the pretend servos move at
SIM_TILT = {"upright": (0.0, 0.0, 9.81), "front": (-9.6, 0.0, 2.0), "back": (9.6, 0.0, 2.0)}


class SimIO:
    def __init__(self, hwi):
        self.hwi = hwi

    def enable_torque(self, ids):
        self.hwi.torque = True

    def disable_torque(self, ids):
        self.hwi.torque = False

    def read_present_position(self, ids):
        return [0.0 for _ in ids]


class SimHWI:
    def __init__(self):
        self.joints = dict(JOINTS)
        self.init_pos = dict(INIT_POS)
        self.pos = np.array(list(INIT_POS.values()))
        self.goal = self.pos.copy()
        self.torque = True
        self.t = time.time()
        self.io = SimIO(self)

    def _advance(self):
        now = time.time()
        dt, self.t = min(0.1, now - self.t), now
        if self.torque:
            step = SERVO_SPEED * dt
            self.pos += np.clip(self.goal - self.pos, -step, step)

    def set_position_all(self, d):
        for i, n in enumerate(self.joints):
            if n in d:
                self.goal[i] = d[n]

    def get_present_positions(self, ignore=()):
        self._advance()
        return np.round(self.pos.copy(), 3)

    def get_present_velocities(self, ignore=()):
        return np.zeros(14)

    def turn_on(self):
        self.torque = True
        self.set_position_all(self.init_pos)

    def turn_off(self):
        self.torque = False


class NullController:
    """No pad and no terminal (run from a script or the background): no sticks, no buttons."""

    def __init__(self, *a, **k):
        self.head_control_mode = False
        self.buttons = Buttons()

    def get_last_command(self):
        self.buttons.update(*([False] * 8))
        return np.zeros(7), self.buttons, 0.0, 0.0


XBoxController = NullController  # skills.py swaps in KeyboardController when there's a terminal


class RLWalk:
    def __init__(self, onnx_model_path, duck_config_path=None, serial_port=None, control_freq=50,
                 pid=(30, 0, 0), action_scale=0.25, commands=False, pitch_bias=0, save_obs=False,
                 replay_obs=None, cutoff_frequency=None):
        self.duck_config = SimpleNamespace(eyes=False, projector=False, speaker=False, antennas=False,
                                           start_paused=False, phase_frequency_factor_offset=0.0)
        self.pitch_bias = pitch_bias
        self.policy = OnnxInfer(onnx_model_path)
        self.num_dofs = 14
        self.control_freq = control_freq
        self.pid = pid
        self.save_obs = save_obs
        self.saved_obs = []
        self.action_filter = None
        self.hwi = SimHWI()
        self.imu = SimpleNamespace(pitch_bias_deg=0.0)
        self.feet_contacts = SimpleNamespace(stop=lambda: None, get=lambda: np.ones(2))
        self.sim_tilt = "upright"  # the page's sim buttons change this
        self.action_scale = action_scale
        self.last_action = np.zeros(14)
        self.last_last_action = np.zeros(14)
        self.last_last_last_action = np.zeros(14)
        self.init_pos = list(self.hwi.init_pos.values())
        self.motor_targets = np.array(self.init_pos)
        self.prev_motor_targets = np.array(self.init_pos)
        self.last_commands = [0.0] * 7
        self.paused = False
        self.xbox_controller = XBoxController(20)
        self.PRM = SimpleNamespace(nb_steps_in_period=36)
        self.imitation_i = 0
        self.imitation_phase = np.array([0.0, 0.0])
        self.phase_frequency_factor = 1.0
        self.phase_frequency_factor_offset = 0.0
        print("SIMULATED DUCK: no servos, IMU or GPIO (skills.py --sim)")

    def get_obs(self):
        # Pretend recoveries: get-up stands it up, roll-over turns it face down.
        ran = time.time() - getattr(self, "skill_started", time.time())
        skill = getattr(self, "skill", "")
        if skill == "getup" and self.sim_tilt != "upright" and ran > 2.0:
            self.sim_tilt = "upright"
        if skill == "rollover" and self.sim_tilt == "back" and ran > 1.5:
            self.sim_tilt = "front"
        pos = self.hwi.get_present_positions()
        accel = np.array(SIM_TILT[self.sim_tilt], dtype=float)
        if self.sim_tilt == "upright" and self.hwi.torque:
            # a little side-to-side sway while stepping, so the tilt graph moves
            accel[1] = 0.6 * float(self.imitation_phase[1])
        feet = np.array([1.0, 1.0]) if self.sim_tilt == "upright" else np.zeros(2)
        return np.concatenate([
            np.zeros(3), accel, self.last_commands, pos - self.init_pos, np.zeros(14),
            self.last_action, self.last_last_action, self.last_last_last_action,
            self.motor_targets, feet, self.imitation_phase,
        ])
