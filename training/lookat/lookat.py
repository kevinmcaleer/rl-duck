"""Look-at for Open Duck Mini V2: point the head at a target and follow it.

Built on the rl-duck posture env. The command says where to look:

    [height, look_yaw, look_pitch, 0, 0, 0, 0]

look_yaw   -1..1: left/right of the way the feet face, up to 1.3 rad
look_pitch -1..1: below/above the horizon, up to 0.6 rad

The target is measured against the feet and the horizon, not the trunk, so
the policy has to make up for the trunk leaning or swaying. Every 1-3 s the
target picks a new spot and slides there at 0.3-2 rad/s, as a face or a
ball would move; 30% of the time it jumps there at once.

The policy moves the head itself: its head actions are scaled by 1.5 rad
(legs keep 0.25), so the runtime must scale them the same way. The four
head command slots are left at zero.

On the duck the camera's job is to turn what it sees into look_yaw and
look_pitch; that is separate runtime work.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco_playground._src import mjx_env

from . import posture

HEAD = np.arange(5, 9)


def default_config() -> config_dict.ConfigDict:
    cfg = posture.default_config()
    cfg.head_action_scale = 1.5  # rad, for actions 5-8
    cfg.look_yaw_max = 1.3
    cfg.look_pitch_max = 0.6
    cfg.look_hold_range = [50, 150]  # steps between new targets
    cfg.look_speed_range = [0.3, 2.0]  # rad/s
    cfg.reward_config.scales.head_pos = 0.0  # the head is the policy's now
    cfg.reward_config.scales.look = 6.0
    cfg.reward_config.look_sigma = 0.05  # 0.22 rad off -> exp(-1)
    return cfg


class LookAt(posture.Posture):
    def __init__(
        self,
        task: str = "flat_terrain_backlash",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)

    def _post_init(self) -> None:
        super()._post_init()
        m = self._mj_model
        self._head_body = m.body("head_assembly").id
        self._foot_bodies = np.array([m.body("foot_assembly").id, m.body("foot_assembly_2").id])
        d = mujoco.MjData(m)
        d.qpos[:] = m.keyframe("home").qpos
        mujoco.mj_kinematics(m, d)
        # The head's own axis that points where the trunk faces at home.
        trunk_x = d.xmat[self._torso_body_id].reshape(3, 3)[:, 0]
        self._head_fwd = jp.array(d.xmat[self._head_body].reshape(3, 3).T @ trunk_x)
        scale = np.full(14, self._config.action_scale)
        scale[HEAD] = self._config.head_action_scale
        self._action_scale_vec = jp.array(scale)

    # ------------------------------------------------------------- measures
    def gaze(self, data) -> jax.Array:
        return data.xmat[self._head_body] @ self._head_fwd

    def target_dir(self, data, cmd) -> jax.Array:
        c = self._config
        feet_x = data.xmat[self._foot_bodies][:, :, 0].mean(axis=0)
        base_yaw = jp.arctan2(feet_x[1], feet_x[0])
        yaw = base_yaw + cmd[1] * c.look_yaw_max
        pitch = cmd[2] * c.look_pitch_max
        return jp.array([jp.cos(pitch) * jp.cos(yaw), jp.cos(pitch) * jp.sin(yaw), jp.sin(pitch)])

    # ------------------------------------------------------------- targets
    def _new_goal(self, rng):
        k = jax.random.split(rng, 4)
        c = self._config
        goal = jax.random.uniform(k[0], (2,), minval=-1.0, maxval=1.0)
        speed = jax.random.uniform(k[1], minval=c.look_speed_range[0], maxval=c.look_speed_range[1])
        speed = jp.where(jax.random.bernoulli(k[2], 0.3), 100.0, speed)
        hold = jax.random.randint(k[3], (), c.look_hold_range[0], c.look_hold_range[1])
        return goal, speed, hold

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k1, k2 = jax.random.split(rng, 3)
        state = super().reset(rng)
        info = state.info
        info["look"] = jax.random.uniform(k1, (2,), minval=-1.0, maxval=1.0)
        info["look_goal"], info["look_speed"], info["look_hold"] = self._new_goal(k2)
        info["command"] = info["command"].at[1:3].set(info["look"]).at[3:].set(0.0)
        return state

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = state.info
        c = self._config
        # Slide the target towards its goal; per slot, in rad/s of real angle.
        rate = info["look_speed"] * self.dt / jp.array([c.look_yaw_max, c.look_pitch_max])
        info["look"] = info["look"] + jp.clip(info["look_goal"] - info["look"], -rate, rate)
        info["look_hold"] = info["look_hold"] - 1
        info["rng"], k = jax.random.split(info["rng"])
        goal, speed, hold = self._new_goal(k)
        new = info["look_hold"] <= 0
        info["look_goal"] = jp.where(new, goal, info["look_goal"])
        info["look_speed"] = jp.where(new, speed, info["look_speed"])
        info["look_hold"] = jp.where(new, hold, info["look_hold"])
        info["command"] = info["command"].at[1:3].set(info["look"]).at[3:].set(0.0)
        state = super().step(state, action)
        # Posture may have drawn a new command: keep its height, not its head.
        state.info["command"] = state.info["command"].at[1:3].set(state.info["look"]).at[3:].set(0.0)
        return state

    # ------------------------------------------------------------- rewards
    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        r = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        err = 1.0 - jp.clip(self.gaze(data) @ self.target_dir(data, info["command"]), -1.0, 1.0)
        # 1 - cos(angle) ~ angle^2 / 2
        r["look"] = jp.exp(-2.0 * err / self._config.reward_config.look_sigma)
        return r
