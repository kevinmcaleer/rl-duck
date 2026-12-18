"""Safe falling for Open Duck Mini V2: when a fall can't be stopped, land well.

Built on the rl-duck sit env and its body-collision model
(task flat_terrain_backlash_body).

Every episode starts standing but already toppling: the duck is tilted
6-26 degrees about its feet in a random direction and spinning further that
way at 1.5-3.5 rad/s. Most of these falls can't be stopped. The policy
learns to keep the head off the floor, slow the fall (crouch, put the bottom
down) and come to rest without slamming. Catching itself is fine too.

Rewards: head and neck boxes touching the floor cost the most; fast downward
speed of the trunk and fast spinning cost; the head kept high pays a little.
Nothing ends an episode except a NaN. Episodes are 3 s.

Action scale is 1.0 rad, as for sit and get-up.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
from mujoco_playground._src import mjx_env
from mujoco_playground._src.collision import geoms_colliding

from playground.common.rewards import cost_action_rate, cost_torques

from . import sit


def default_config() -> config_dict.ConfigDict:
    cfg = sit.default_config()
    cfg.ppo_episode_length = 150  # 3 s
    cfg.tilt_range = [0.1, 0.45]  # rad
    cfg.spin_range = [1.5, 3.5]  # rad/s
    cfg.reward_config = config_dict.create(
        scales=config_dict.create(
            head_contact=-10.0,
            head_high=1.0,
            fall_speed=-2.0,
            spin=-0.05,
            torques=-1.0e-3,
            action_rate=-0.05,
            joint_vel=-1.0e-3,
        ),
    )
    return cfg


class SafeFall(sit.Sit):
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
        self._head_body = m.body("head_assembly").id
        d = mujoco.MjData(m)
        d.qpos[:] = m.keyframe("home").qpos
        mujoco.mj_kinematics(m, d)
        self._home_head_z = float(d.xpos[self._head_body][2])

    # ------------------------------------------------------------------ reset
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_dir, k_tilt, k_spin = jax.random.split(rng, 4)
        state = super().reset(rng)
        c = self._config
        qpos, qvel = state.data.qpos, state.data.qvel
        a = self._floating_base_qpos_addr
        v = self._floating_base_qvel_addr
        root = qpos[a : a + 3]
        pivot = root.at[2].set(0.0)  # under the trunk, on the floor
        fall_dir = jax.random.uniform(k_dir, maxval=2 * jp.pi)
        axis = jp.array([-jp.sin(fall_dir), jp.cos(fall_dir), 0.0])
        tilt = jax.random.uniform(k_tilt, minval=c.tilt_range[0], maxval=c.tilt_range[1])
        spin = jax.random.uniform(k_spin, minval=c.spin_range[0], maxval=c.spin_range[1])
        q_tilt = math.axis_angle_to_quat(axis, tilt)
        new_root = pivot + math.rotate(root - pivot, q_tilt)
        # Lift so the low edge of the feet doesn't start in the floor.
        new_root = new_root.at[2].add(0.06 * jp.sin(tilt))
        qpos = qpos.at[a : a + 3].set(new_root)
        qpos = qpos.at[a + 3 : a + 7].set(math.quat_mul(q_tilt, qpos[a + 3 : a + 7]))
        omega = axis * spin  # world frame
        qvel = qvel.at[v : v + 3].set(jp.cross(omega, new_root - pivot))
        # Free joint angular velocity is in the body frame.
        qvel = qvel.at[v + 3 : v + 6].set(math.rotate(omega, math.quat_inv(qpos[a + 3 : a + 7])))
        data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=state.data.ctrl)
        info = state.info
        contact = jp.array(
            [geoms_colliding(data, g, self._floor_geom_id) for g in self._feet_geom_id]
        )
        obs = self._get_obs(data, info, contact)
        return state.replace(data=data, obs=obs, info=info)

    # ------------------------------------------------------------- measures
    def head_hit(self, data: mjx.Data) -> jax.Array:
        return jp.any(
            jp.array([geoms_colliding(data, g, self._floor_geom_id) for g in self._no_touch])
        )

    # ------------------------------------------------------------- rewards
    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        del metrics, first_contact, done, contact
        qvel = self.get_actuator_joints_qvel(data.qvel)
        v = self._floating_base_qvel_addr
        down = jp.clip(-data.qvel[v + 2], 0.0, None)  # only falling speed counts
        return {
            "head_contact": self.head_hit(data).astype(jp.float32),
            "head_high": jp.clip(data.xpos[self._head_body][2] / self._home_head_z, 0.0, 1.0),
            "fall_speed": jp.nan_to_num(jp.square(down)),
            "spin": jp.nan_to_num(jp.sum(jp.square(data.qvel[v + 3 : v + 6]))),
            "torques": cost_torques(data.actuator_force),
            "action_rate": cost_action_rate(action, info["last_act"]),
            "joint_vel": jp.nan_to_num(jp.sum(jp.square(qvel))),
        }
