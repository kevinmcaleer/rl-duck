"""Rough-ground walk for Open Duck Mini V2: bumps, slopes and small steps.

The upstream walk (joystick env, with the rl-duck M1 and M6 changes) on the
ground made by training/rough/make_terrain.py (task rough_terrain_duck).

Every episode starts somewhere new on the 16 x 16 m ground, so the policy
can't learn one patch by heart: x and y are random within `spawn_half` of
the middle, and the duck is set down on the ground's height there.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco_playground._src import mjx_env

from . import joystick


def default_config() -> config_dict.ConfigDict:
    cfg = joystick.default_config()
    cfg.spawn_half = 7.0  # m
    # Collisions with the height field take far more GPU memory than with a
    # plane: 8192 envs ran a 24 GB card out of memory.
    cfg.ppo_num_envs = 4096
    return cfg


class RoughWalk(joystick.Joystick):
    def __init__(
        self,
        task: str = "rough_terrain_duck",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)
        m = self._mj_model
        nrow, ncol = int(m.hfield_nrow[0]), int(m.hfield_ncol[0])
        self._hf = jp.array(np.asarray(m.hfield_data).reshape(nrow, ncol) * m.hfield_size[0][2])
        self._hf_half = jp.array(m.hfield_size[0][:2])

    def ground_z(self, xy: jax.Array) -> jax.Array:
        """Ground height under xy (bilinear, MuJoCo's row = y, column = x)."""
        nrow, ncol = self._hf.shape
        u = (xy[0] / self._hf_half[0] + 1) / 2 * (ncol - 1)
        v = (xy[1] / self._hf_half[1] + 1) / 2 * (nrow - 1)
        c0 = jp.clip(jp.floor(u).astype(int), 0, ncol - 2)
        r0 = jp.clip(jp.floor(v).astype(int), 0, nrow - 2)
        fu, fv = u - c0, v - r0
        h = self._hf
        return (
            h[r0, c0] * (1 - fu) * (1 - fv) + h[r0, c0 + 1] * fu * (1 - fv)
            + h[r0 + 1, c0] * (1 - fu) * fv + h[r0 + 1, c0 + 1] * fu * fv
        )

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k = jax.random.split(rng)
        state = super().reset(rng)
        half = self._config.spawn_half
        xy = jax.random.uniform(k, (2,), minval=-half, maxval=half)
        # Highest ground under the feet, so neither foot starts buried.
        foot = jp.array([[0.06, 0.06], [0.06, -0.06], [-0.06, 0.06], [-0.06, -0.06], [0, 0]])
        z = jp.max(jax.vmap(self.ground_z)(xy + foot))
        a = self._floating_base_qpos_addr
        qpos = state.data.qpos
        qpos = qpos.at[a : a + 2].add(xy).at[a + 2].add(z + 0.002)
        data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=state.data.qvel, ctrl=state.data.ctrl)
        return state.replace(data=data)
