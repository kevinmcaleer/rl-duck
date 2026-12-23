"""Stand on one leg, for Open Duck Mini V2.

Command: [0, side, 0, neck_pitch, head_pitch, head_yaw, head_roll] where
side is +1 (lift the left foot), -1 (lift the right foot) or 0 (both feet
down, as posture). Each command is held 4 s.

A sim check (2026-12-23) found that a fixed pose can't do this: the feet are
17 cm apart, the ankle has no roll joint, and the hip roll (+/-25 deg) can't
lean a leg far enough to put the body over one flat foot, so a planted foot
rolls onto its edge. Whatever the policy learns here has to balance
actively, probably on the edge of the standing foot or in short holds.

Rewards while a side is commanded:
  lift  - the other foot is off the ground and the standing foot is down,
          scaled by how high the lifted foot is (full at 3 cm)
  posture's feet_air, height and hip_yaw_roll terms are switched off
Posture's other terms (alive, orientation, slip, torques, smoothness) stay.

Action scale 0.5 rad (posture uses 0.25) so the hip roll can use its range.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict

from . import posture


def default_config() -> config_dict.ConfigDict:
    cfg = posture.default_config()
    cfg.action_scale = 0.5
    cfg.command_resample_steps = 200
    cfg.lift_height = 0.03
    cfg.reward_config.scales.lift = 12.0
    cfg.push_config.magnitude_range = [0.05, 0.3]
    return cfg


class OneLeg(posture.Posture):
    def __init__(
        self,
        task: str = "flat_terrain_backlash",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        r = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        side = info["command"][1]
        on = jp.abs(side) > 0.5
        # contact order: left, right. side +1 lifts the left foot.
        lifted = jp.where(side > 0, 0, 1)
        stance = 1 - lifted
        feet_z = data.site_xpos[self._feet_site_id][:, 2]
        height = jp.clip((feet_z[lifted] - feet_z[stance]) / self._config.lift_height, 0.0, 1.0)
        up = (~contact[lifted]) & contact[stance]
        r["lift"] = on * up * height
        r["feet_air"] = r["feet_air"] * (1 - on)
        r["height"] = r["height"] * (1 - on)
        r["hip_yaw_roll"] = r["hip_yaw_roll"] * (1 - on)
        return r

    def sample_command(self, rng: jax.Array) -> jax.Array:
        r = jax.random.split(rng, 3)
        side = jax.random.choice(r[0], jp.array([-1.0, 0.0, 1.0]), p=jp.array([0.4, 0.2, 0.4]))
        head = super().sample_command(r[1])[3:] * jax.random.bernoulli(r[2], 0.3)
        return jp.hstack([0.0, side, 0.0, head])
