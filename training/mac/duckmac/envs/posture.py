"""Posture: crouch, stand tall, move the neck and head (rl-duck training/posture).

Command: [height, 0, 0, neck_pitch, head_pitch, head_yaw, head_roll], height
-1 (deepest crouch) .. 0 (home) .. +1 (tallest). The gait phase in the
observation is fixed at (1, 0). Built on the upstream standing env: base
velocity noise at reset +/-0.5, lower gyro/accelerometer noise.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from .base import HEAD, DuckEnv, base_config

HIP_YAW_ROLL = np.array([0, 1, 9, 10])


def posture_config() -> Config:
    c = base_config()
    c.noise.gyro = 0.05
    c.noise.accelerometer = 0.005
    c.reset_qvel = 0.5
    c.command_resample_steps = 250  # 5 s per pose
    c.crouch_offset = -0.012  # m at height -1
    c.tall_offset = 0.028  # m at height +1
    c.height_sigma = 0.0001
    c.reward_scales = Config.make(
        dict(
            alive=20.0,
            height=8.0,
            head_pos=-2.0,
            orientation=-0.5,
            torques=-1.0e-3,
            action_rate=-0.375,
            feet_slip=-1.0,
            feet_air=-2.0,
            hip_yaw_roll=-0.5,
            joint_vel=-1.0e-3,
        )
    )
    return c


class Posture(DuckEnv):
    name = "posture"

    @classmethod
    def default_config(cls) -> Config:
        return posture_config()

    def setup(self) -> None:
        import mujoco

        d = mujoco.MjData(self.model)
        d.qpos[:] = self.init_qpos
        mujoco.mj_kinematics(self.model, d)
        feet_z = np.mean([d.site_xpos[s][2] for s in self.idx.feet_sites])
        self.home_height = float(d.xpos[self.idx.torso_body][2] - feet_z)

    def height_target(self) -> np.ndarray:
        h = self.command[:, 0]
        off = np.where(h >= 0, h * self.cfg.tall_offset, -h * self.cfg.crouch_offset)
        return self.home_height + off

    def sample_command(self, k: int) -> np.ndarray:
        r = self.rng
        height = r.uniform(-1.0, 1.0, k)
        height = np.where(r.random(k) < 0.3, np.sign(height), height)
        head = self.head_command(k)
        head[r.random(k) < 0.2] = 0.0
        cmd = np.zeros((k, 7))
        cmd[:, 0] = height
        cmd[:, 3:] = head
        cmd[r.random(k) < 0.1] = 0.0
        return cmd

    def extra_priv(self) -> list[np.ndarray]:
        return [self.trunk_height_above_feet()[:, None] - self.height_target()[:, None]]

    def rewards(self, action: np.ndarray) -> dict[str, np.ndarray]:
        q, qd = self.servo_qpos(), self.servo_qvel()
        err = self.trunk_height_above_feet() - self.height_target()
        head_target = self.default_actuator[HEAD] + self.command[:, 3:]
        slip = (np.linalg.norm(self.feet_vel[:, :, :2], axis=-1) * self.contact).sum(1)
        return {
            "alive": np.ones(self.n),
            "height": np.exp(-np.square(err) / self.cfg.height_sigma),
            "head_pos": np.square(q[:, HEAD] - head_target).sum(1),
            "orientation": np.square(self.up[:, :2]).sum(1),
            "torques": np.square(self.actuator_force).sum(1),
            "action_rate": np.square(action - self.last_act).sum(1),
            "feet_slip": slip,
            "feet_air": 2.0 - self.contact.sum(1),
            "hip_yaw_roll": np.abs(q[:, HIP_YAW_ROLL] - self.default_actuator[HIP_YAW_ROLL]).sum(1),
            "joint_vel": np.square(qd).sum(1),
        }
