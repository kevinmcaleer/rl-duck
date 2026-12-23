"""Jump, for Open Duck Mini V2.

Command: [0, jump, 0, 0, 0, 0, 0] where jump is 1 (jump, again and again
while it is held) or 0 (stand still, as posture). Each command is held
3 s, so the policy also learns to land and settle.

A sim check (2026-12-23) with a scripted crouch-then-extend found the
servos (3.23 Nm, 5.24 rad/s) can get both feet off the ground for about
0.2 s, landing upright, so a small hop is physically possible.

Rewards while jump is commanded:
  air         - both feet off the ground
  jump_height - how far the trunk rises above its standing height while
                both feet are off the ground (full at 5 cm)
  posture's feet_air, height, slip and hip_yaw_roll terms are switched off
Falling over ends the episode (and loses the alive reward), so the policy
has to land on its feet.

Action scale 1.0 rad (posture uses 0.25): a jump needs the knees to swing
about 0.8 rad. Servo speed is limited to 5.24 rad/s as in posture.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict

from . import posture


def default_config() -> config_dict.ConfigDict:
    cfg = posture.default_config()
    cfg.action_scale = 1.0
    cfg.command_resample_steps = 150
    cfg.jump_height = 0.05
    cfg.reward_config.scales.air = 15.0
    cfg.reward_config.scales.jump_height = 15.0
    cfg.push_config.magnitude_range = [0.05, 0.3]
    return cfg


class Jump(posture.Posture):
    def __init__(
        self,
        task: str = "flat_terrain_backlash",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        r = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        on = info["command"][1] > 0.5
        airborne = ~contact[0] & ~contact[1]
        rise = data.xpos[self._torso_body_id][2] - self._stand_z
        r["air"] = on * airborne
        r["jump_height"] = on * airborne * jp.clip(rise / self._config.jump_height, 0.0, 1.0)
        for k in ("feet_air", "height", "feet_slip", "hip_yaw_roll"):
            r[k] = r[k] * (1 - on)
        return r

    def _post_init(self) -> None:
        super()._post_init()
        import mujoco
        m = self._mj_model
        d = mujoco.MjData(m)
        d.qpos[:] = m.keyframe("home").qpos
        d.ctrl[:] = m.keyframe("home").ctrl
        for _ in range(1000):
            mujoco.mj_step(m, d)
        self._stand_z = float(d.xpos[self._torso_body_id][2])

    def sample_command(self, rng: jax.Array) -> jax.Array:
        jump = jax.random.bernoulli(rng, 0.6).astype(jp.float32)
        return jp.hstack([0.0, jump, 0.0, 0.0, 0.0, 0.0, 0.0])
