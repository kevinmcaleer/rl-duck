"""Expressive moves for Open Duck Mini V2: nods, a wiggle dance, looking around.

Built on the rl-duck posture env. Two command slots the posture policy left
at zero now move the body:

    [height, sway, twist, neck_pitch, head_pitch, head_yaw, head_roll]

sway  -1..1: shift the trunk sideways over the feet, up to 2 cm
twist -1..1: turn the trunk on the hips, up to 0.25 rad

Posture trained on commands that jump every 5 s. Here every command slot
moves smoothly and quickly: each is a base value plus a sine wave
(0.2-1.5 Hz), redrawn every 4 s, so the policy learns to follow the moving
commands a gesture is made of. The runtime plays the gestures (nod, wiggle
dance, look around) by feeding these commands over time.

Action scale stays 0.25, so a posture checkpoint can be continued.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from . import posture


def default_config() -> config_dict.ConfigDict:
    cfg = posture.default_config()
    cfg.sway_max = 0.02  # m
    cfg.twist_max = 0.25  # rad
    cfg.freq_range = [0.2, 1.5]  # Hz
    cfg.command_resample_steps = 200  # 4 s per gesture
    cfg.push_config.magnitude_range = [0.1, 0.5]  # gentle: this is a show
    cfg.reward_config.scales.sway = 4.0
    cfg.reward_config.scales.twist = 4.0
    cfg.reward_config.sway_sigma = 0.008**2
    cfg.reward_config.twist_sigma = 0.08**2
    return cfg


class Express(posture.Posture):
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
        self._foot_bodies = np.array([m.body("foot_assembly").id, m.body("foot_assembly_2").id])
        d = mujoco.MjData(m)
        d.qpos[:] = m.keyframe("home").qpos
        mujoco.mj_kinematics(m, d)
        sway, twist = self._sway_twist_np(d)
        self._home_sway, self._home_twist = float(sway), float(twist)

    # ------------------------------------------------------------- measures
    def _sway_twist_np(self, d):
        return self.sway_twist(d, xp=np)

    def sway_twist(self, data, xp=jp):
        """Trunk sideways offset over the feet (m) and trunk yaw on the feet (rad)."""
        mats = data.xmat.reshape(-1, 3, 3)  # MjData keeps it flat
        feet_x = mats[self._foot_bodies][:, :, 0].mean(axis=0)
        fwd = feet_x * xp.array([1.0, 1.0, 0.0])
        fwd = fwd / (xp.linalg.norm(fwd) + 1e-6)
        left = xp.array([-fwd[1], fwd[0], 0.0])
        mid = data.xpos[self._foot_bodies].mean(axis=0)
        sway = (data.xpos[self._torso_body_id] - mid) @ left
        tx = mats[self._torso_body_id][:, 0]
        twist = xp.arctan2(fwd[0] * tx[1] - fwd[1] * tx[0], fwd[0] * tx[0] + fwd[1] * tx[1])
        return sway, twist

    # ------------------------------------------------------------- gestures
    def _limits(self):
        c = self._config
        f = c.head_range_factor
        ranges = [c.neck_pitch_range, c.head_pitch_range, c.head_yaw_range, c.head_roll_range]
        lo = jp.array([-1.0, -1.0, -1.0] + [r[0] * f for r in ranges])
        hi = jp.array([1.0, 1.0, 1.0] + [r[1] * f for r in ranges])
        return lo, hi

    def _new_gesture(self, rng: jax.Array) -> jax.Array:
        """(7, 4): base, amplitude, frequency, phase for every command slot."""
        c = self._config
        lo, hi = self._limits()
        k = jax.random.split(rng, 5)
        base = jax.random.uniform(k[0], (7,), minval=lo, maxval=hi) * 0.5
        amp = jax.random.uniform(k[1], (7,)) * (hi - lo) / 2
        on = jax.random.bernoulli(k[2], 0.5, (7,))  # about half the slots move
        amp = amp * on
        base = base * jax.random.bernoulli(k[3], 0.7, (7,))
        freq = jax.random.uniform(k[4], (7,), minval=c.freq_range[0], maxval=c.freq_range[1])
        phase = jax.random.uniform(jax.random.fold_in(rng, 9), (7,), maxval=2 * jp.pi)
        return jp.stack([base, amp, freq, phase], axis=1)

    def _command_at(self, g: jax.Array, t: jax.Array) -> jax.Array:
        lo, hi = self._limits()
        cmd = g[:, 0] + g[:, 1] * jp.sin(2 * jp.pi * g[:, 2] * t + g[:, 3])
        return jp.clip(cmd, lo, hi)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k = jax.random.split(rng)
        state = super().reset(rng)
        state.info["gesture"] = self._new_gesture(k)
        state.info["g_t"] = jp.zeros(())
        state.info["command"] = self._command_at(state.info["gesture"], 0.0)
        return state

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        state.info["command"] = self._command_at(state.info["gesture"], state.info["g_t"])
        state = super().step(state, action)
        new = state.info["step"] == 0  # posture just started a new command period
        state.info["rng"], k = jax.random.split(state.info["rng"])
        state.info["gesture"] = jp.where(new, self._new_gesture(k), state.info["gesture"])
        state.info["g_t"] = jp.where(new, 0.0, state.info["g_t"] + self.dt)
        return state

    # ------------------------------------------------------------- rewards
    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        r = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        c = self._config
        sway, twist = self.sway_twist(data)
        cmd = info["command"]
        sway_err = sway - self._home_sway - cmd[1] * c.sway_max
        twist_err = twist - self._home_twist - cmd[2] * c.twist_max
        r["sway"] = jp.exp(-jp.square(sway_err) / c.reward_config.sway_sigma)
        r["twist"] = jp.exp(-jp.square(twist_err) / c.reward_config.twist_sigma)
        return r
