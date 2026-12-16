"""Sit task for Open Duck Mini V2: sit on its bottom with the soles facing forward.

Built on the rl-duck posture env. Needs the body-collision model
(task flat_terrain_backlash_body, made by training/common/body_collision.py),
because upstream only the soles touch the floor.

Every episode starts standing. The policy learns to lower itself back onto
the trunk, lean back about 45 degrees and lift the feet so the soles face
forward, then hold still. Nothing ends an episode except a NaN.

Command: all zeros (sit has no command). Head commands still work, but are
not trained.

Action scale is 1.0 rad (walk and posture use 0.25), so the legs can reach
the sitting pose. The runtime must use the same scale for this policy.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.collision import geoms_colliding

from playground.common.rewards import cost_action_rate, cost_torques

from . import posture

# Boxes that must not touch the floor when sitting.
NO_TOUCH = [
    "head_assembly_box",
    "neck_yaw_assembly_box",
    "head_pitch_to_yaw_box",
    "neck_pitch_assembly_box",
]
# Leg joints in actuator order: hip pitch, knee, ankle for each side.
LEG = np.array([2, 3, 4, 11, 12, 13])
HIP_YAW_ROLL = np.array([0, 1, 9, 10])


def default_config() -> config_dict.ConfigDict:
    cfg = posture.default_config()
    cfg.ppo_episode_length = 300  # 6 s: about 2 s to sit, then hold
    cfg.action_scale = 1.0
    cfg.push_config.enable = False
    cfg.lean_target = 0.85  # rad back from upright (about 49 degrees)
    # Leg pose found by a kinematic search (hip 0.15 flexed, knee 0.75,
    # ankle 0), only a weak hint: the policy may find its own.
    cfg.sit_legs = [-0.15, 0.75, 0.0, 0.15, 0.75, 0.0]
    cfg.reward_config = config_dict.create(
        scales=config_dict.create(
            seat=4.0,
            lean=4.0,
            soles=2.0,
            pose=1.0,
            head_contact=-6.0,
            body_vel=-0.1,
            torques=-1.0e-3,
            action_rate=-0.2,
            hip_yaw_roll=-0.5,
            joint_vel=-1.0e-3,
        ),
        lean_sigma=0.05,  # 0.22 rad off -> exp(-1)
        pose_sigma=0.5,
    )
    return cfg


class Sit(posture.Posture):
    def __init__(
        self,
        task: str = "flat_terrain_backlash_body",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)

    def _post_init(self) -> None:
        super()._post_init()
        m = self._mj_model
        self._trunk_box = m.geom("trunk_assembly_box").id
        self._no_touch = [m.geom(n).id for n in NO_TOUCH]
        self._foot_bodies = np.array([m.body("foot_assembly").id, m.body("foot_assembly_2").id])
        # Each foot's sole normal in its own frame: the local vector that
        # points straight down in the home pose.
        d = mujoco.MjData(m)
        d.qpos[:] = m.keyframe("home").qpos
        mujoco.mj_kinematics(m, d)
        self._sole_local = jp.array(
            [d.xmat[b].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0]) for b in self._foot_bodies]
        )
        self._sit_legs = jp.array(self._config.sit_legs)

    def _get_termination(self, data: mjx.Data) -> jax.Array:
        return jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()

    def sample_command(self, rng: jax.Array) -> jax.Array:
        del rng
        return jp.zeros(7)

    # ------------------------------------------------------------- measures
    def lean_back(self, data: mjx.Data) -> jax.Array:
        """Angle the trunk leans back from upright, rad (forward is negative)."""
        x_axis = data.xmat[self._torso_body_id][:, 0]
        return jp.arcsin(jp.clip(x_axis[2], -1.0, 1.0))

    def heading(self, data: mjx.Data) -> jax.Array:
        """The trunk's forward direction, flattened onto the floor."""
        x_axis = data.xmat[self._torso_body_id][:, 0]
        flat = x_axis.at[2].set(0.0)
        return flat / (jp.linalg.norm(flat) + 1e-6)

    def sole_forward(self, data: mjx.Data) -> jax.Array:
        """How much each sole faces the way the duck faces: 1 = straight ahead.

        Resets turn the duck to a random yaw, so this is measured against the
        trunk's heading, not the world x axis.
        """
        mats = data.xmat[self._foot_bodies]  # (2, 3, 3)
        normals = jp.einsum("bij,bj->bi", mats, self._sole_local)
        return normals @ self.heading(data)

    def seated(self, data: mjx.Data) -> jax.Array:
        return geoms_colliding(data, self._trunk_box, self._floor_geom_id)

    # ------------------------------------------------------------- rewards
    def _get_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict[str, Any],
        metrics: dict[str, Any],
        done: jax.Array,
        first_contact: jax.Array,
        contact: jax.Array,
    ) -> dict[str, jax.Array]:
        del metrics, first_contact, done, contact
        c = self._config.reward_config
        qpos = self.get_actuator_joints_qpos(data.qpos)
        qvel = self.get_actuator_joints_qvel(data.qvel)
        head_hit = jp.any(
            jp.array([geoms_colliding(data, g, self._floor_geom_id) for g in self._no_touch])
        )
        base_vel = data.qvel[self._floating_base_qvel_addr : self._floating_base_qvel_addr + 6]
        lean_err = self.lean_back(data) - self._config.lean_target
        return {
            "seat": self.seated(data).astype(jp.float32),
            "lean": jp.exp(-jp.square(lean_err) / c.lean_sigma),
            "soles": jp.mean(jp.clip(self.sole_forward(data), 0.0, 1.0)),
            "pose": jp.exp(-jp.sum(jp.square(qpos[LEG] - self._sit_legs)) / c.pose_sigma),
            "head_contact": head_hit.astype(jp.float32),
            "body_vel": jp.nan_to_num(jp.sum(jp.square(base_vel))),
            "torques": cost_torques(data.actuator_force),
            "action_rate": cost_action_rate(action, info["last_act"]),
            "hip_yaw_roll": jp.sum(
                jp.abs(qpos[HIP_YAW_ROLL] - self._default_actuator[HIP_YAW_ROLL])
            ),
            "joint_vel": jp.nan_to_num(jp.sum(jp.square(qvel))),
        }
