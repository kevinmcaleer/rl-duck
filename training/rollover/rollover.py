"""Roll-over task for Open Duck Mini V2: from lying on its back to its front or side.

The get-up policy stands up from face down or a side every time, but almost
never from the back: it would have to roll over first. This env teaches just
that roll. The switcher runs it when the IMU says the duck is on its back,
then hands over to get-up.

Built on the get-up env (same body-collision model and start bank, but only
back starts). "On its back" means the trunk's forward axis points up: in the
IMU that is accel x / |accel| near +1.

Action scale 1.0, 6 s episodes, nothing ends an episode except a NaN.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx

from playground.common.rewards import cost_action_rate, cost_torques

from . import getup

ROLLED = 0.3  # forward axis z below this counts as off its back


def default_config() -> config_dict.ConfigDict:
    cfg = getup.default_config()
    cfg.ppo_episode_length = 300  # 6 s
    cfg.start_kinds = ["on_back"]
    cfg.bank_seed = 1
    cfg.reward_config = config_dict.create(
        scales=config_dict.create(
            roll=4.0,
            rolled=4.0,
            torques=-1.0e-3,
            action_rate=-0.05,
            joint_vel=-1.0e-3,
        ),
    )
    return cfg


class Rollover(getup.GetUp):
    def __init__(
        self,
        task: str = "flat_terrain_backlash_body",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)

    def forward_up(self, data: mjx.Data) -> jax.Array:
        """World z of the trunk's forward axis: +1 on its back, -1 face down."""
        return data.xmat[self._torso_body_id][2, 0]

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
        qvel = self.get_actuator_joints_qvel(data.qvel)
        f = self.forward_up(data)
        return {
            # Dense: 0 flat on its back, 1 face down.
            "roll": (1.0 - f) / 2.0,
            "rolled": (f < ROLLED).astype(jp.float32),
            "torques": cost_torques(data.actuator_force),
            "action_rate": cost_action_rate(action, info["last_act"]),
            "joint_vel": jp.nan_to_num(jp.sum(jp.square(qvel))),
        }
