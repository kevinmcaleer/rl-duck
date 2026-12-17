"""Push-proof standing for Open Duck Mini V2: catch itself when bumped.

Built on the rl-duck posture env, so it takes the same commands (height and
the four head commands) and can replace the posture policy on the duck.

What changes from posture:
- Shoves come every 1.5-3.5 s at up to 1.4 m/s, each with a pitch and roll
  kick of up to 1.2 rad/s, so the duck must catch itself forwards, backwards
  and sideways.
- The penalties that kept the feet planted (feet in the air, sliding feet,
  hip yaw/roll) are much smaller, so taking a step to catch itself pays off.
- The trunk's speed is penalised, so after a step it stops rather than
  wanders.
- An episode ends when the trunk tips past 60 degrees (upstream: 90).

Action scale stays 0.25, so a posture checkpoint can be continued.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx

from . import posture


def default_config() -> config_dict.ConfigDict:
    cfg = posture.default_config()
    cfg.push_config.interval_range = [1.5, 3.5]
    cfg.push_config.magnitude_range = [0.2, 1.4]
    cfg.push_config.kick_roll_pitch = [1.2, 1.2]  # rad/s, roll then pitch
    cfg.fall_cos = 0.5  # trunk up-axis z below this (60 degrees) ends it
    cfg.reward_config.scales.feet_air = -0.3
    cfg.reward_config.scales.feet_slip = -0.2
    cfg.reward_config.scales.hip_yaw_roll = -0.1
    cfg.reward_config.scales.orientation = -1.0
    cfg.reward_config.scales.base_vel = -0.5
    return cfg


class PushStand(posture.Posture):
    def __init__(
        self,
        task: str = "flat_terrain_backlash",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)

    def _get_termination(self, data: mjx.Data) -> jax.Array:
        fell = self.get_gravity(data)[-1] < self._config.fall_cos
        return fell | jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        r = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        a = self._floating_base_qvel_addr
        r["base_vel"] = jp.nan_to_num(jp.sum(jp.square(data.qvel[a : a + 2])))
        return r
