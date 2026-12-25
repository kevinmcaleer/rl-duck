"""Posture-based skills: push-proof stand, gestures, look-at, one leg, jump
(rl-duck training/stand, express, lookat, oneleg, jump)."""

from __future__ import annotations

import mujoco
import numpy as np

from ..config import Config
from .posture import Posture, posture_config

FOOT_BODIES = ("foot_assembly", "foot_assembly_2")


def _home_data(env) -> mujoco.MjData:
    d = mujoco.MjData(env.model)
    d.qpos[:] = env.init_qpos
    mujoco.mj_kinematics(env.model, d)
    return d


# ------------------------------------------------------------------ stand
def stand_config() -> Config:
    c = posture_config()
    c.push.interval_range = [2.0, 4.0]
    c.push.magnitude_range = [0.1, 0.8]
    c.push.kick_roll_pitch = [0.6, 0.6]
    c.fall_cos = 0.5  # up axis z below this (60 degrees) ends the episode
    s = c.reward_scales
    s.feet_air, s.feet_slip, s.hip_yaw_roll, s.orientation = -0.3, -0.2, -0.1, -1.0
    s.base_vel = -0.5
    return c


class PushStand(Posture):
    """Stand through hard shoves; may step to catch itself."""

    name = "stand"

    @classmethod
    def default_config(cls) -> Config:
        return stand_config()

    def termination(self) -> np.ndarray:
        return self.up[:, 2] < self.cfg.fall_cos

    def rewards(self, action):
        r = super().rewards(action)
        v = self.idx.free_qvel
        r["base_vel"] = np.square(self.qvel[:, v : v + 2]).sum(1)
        return r


# ---------------------------------------------------------------- express
def express_config() -> Config:
    c = posture_config()
    c.sway_max = 0.02  # m
    c.twist_max = 0.25  # rad
    c.freq_range = [0.2, 1.5]  # Hz
    c.command_resample_steps = 200
    c.push.magnitude_range = [0.1, 0.5]
    c.reward_scales.sway = 4.0
    c.reward_scales.twist = 4.0
    c.sway_sigma = 0.008**2
    c.twist_sigma = 0.08**2
    return c


class Express(Posture):
    """Gestures: cmd [height, sway, twist, head x4] following random sine waves."""

    name = "express"

    @classmethod
    def default_config(cls) -> Config:
        return express_config()

    def setup(self) -> None:
        super().setup()
        self.bind_xmat()
        self.foot_bodies = np.array([self.model.body(b).id for b in FOOT_BODIES])
        d = _home_data(self)
        sway, twist = self._sway_twist(d.xmat.reshape(1, -1, 3, 3), d.xpos[None])
        self.home_sway, self.home_twist = float(sway[0]), float(twist[0])
        c = self.cfg
        f = c.head_range_factor
        ranges = [c.neck_pitch_range, c.head_pitch_range, c.head_yaw_range, c.head_roll_range]
        self.lo = np.array([-1.0, -1.0, -1.0] + [r[0] * f for r in ranges])
        self.hi = np.array([1.0, 1.0, 1.0] + [r[1] * f for r in ranges])
        self.gesture = np.zeros((self.n, 7, 4))
        self.g_t = np.zeros(self.n)

    def _sway_twist(self, xmat, xpos):
        fb, torso = self.foot_bodies, self.idx.torso_body
        fwd = xmat[:, fb][..., 0].mean(1) * np.array([1.0, 1.0, 0.0])
        fwd = fwd / (np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-6)
        left = np.stack([-fwd[:, 1], fwd[:, 0], np.zeros(len(fwd))], axis=1)
        mid = xpos[:, fb].mean(1)
        sway = ((xpos[:, torso] - mid) * left).sum(1)
        tx = xmat[:, torso, :, 0]
        twist = np.arctan2(fwd[:, 0] * tx[:, 1] - fwd[:, 1] * tx[:, 0],
                           fwd[:, 0] * tx[:, 0] + fwd[:, 1] * tx[:, 1])
        return sway, twist

    def _new_gesture(self, k: int) -> np.ndarray:
        r, c = self.rng, self.cfg
        lo, hi = self.lo, self.hi
        base = r.uniform(lo, hi, (k, 7)) * 0.5
        amp = r.random((k, 7)) * (hi - lo) / 2 * (r.random((k, 7)) < 0.5)
        base = base * (r.random((k, 7)) < 0.7)
        freq = r.uniform(*c.freq_range, (k, 7))
        phase = r.uniform(0, 2 * np.pi, (k, 7))
        return np.stack([base, amp, freq, phase], axis=2)

    def _command_at(self, g, t):
        cmd = g[:, :, 0] + g[:, :, 1] * np.sin(2 * np.pi * g[:, :, 2] * t[:, None] + g[:, :, 3])
        return np.clip(cmd, self.lo, self.hi)

    def sample_command(self, k: int) -> np.ndarray:
        return np.zeros((k, 7))  # replaced by the gesture at once

    def on_reset(self, ids) -> None:
        self.on_command(ids)

    def on_command(self, ids) -> None:
        self.gesture[ids] = self._new_gesture(len(ids))
        self.g_t[ids] = 0.0
        self.command[ids] = self._command_at(self.gesture[ids], self.g_t[ids])

    def before_step(self) -> None:
        self.command = self._command_at(self.gesture, self.g_t)
        self.g_t = self.g_t + self.dt

    def rewards(self, action):
        r = super().rewards(action)
        c = self.cfg
        sway, twist = self._sway_twist(self.xmat, self.xpos)
        sway_err = sway - self.home_sway - self.command[:, 1] * c.sway_max
        twist_err = twist - self.home_twist - self.command[:, 2] * c.twist_max
        r["sway"] = np.exp(-np.square(sway_err) / c.sway_sigma)
        r["twist"] = np.exp(-np.square(twist_err) / c.twist_sigma)
        return r


# ---------------------------------------------------------------- look at
def lookat_config() -> Config:
    c = posture_config()
    c.head_action_scale = 1.5  # rad, for actions 5-8
    c.look_yaw_max = 1.3
    c.look_pitch_max = 0.6
    c.look_hold_range = [50, 150]  # steps between new targets
    c.look_speed_range = [0.3, 2.0]  # rad/s
    c.reward_scales.head_pos = 0.0
    c.reward_scales.look = 6.0
    c.look_sigma = 0.05
    return c


class LookAt(Posture):
    """Point the head at a target: cmd [height, look_yaw, look_pitch, 0, 0, 0, 0]."""

    name = "lookat"

    @classmethod
    def default_config(cls) -> Config:
        return lookat_config()

    def setup(self) -> None:
        super().setup()
        self.bind_xmat()
        m = self.model
        self.head_body = m.body("head_assembly").id
        self.foot_bodies = np.array([m.body(b).id for b in FOOT_BODIES])
        d = _home_data(self)
        trunk_x = d.xmat[self.idx.torso_body].reshape(3, 3)[:, 0]
        self.head_fwd = d.xmat[self.head_body].reshape(3, 3).T @ trunk_x
        scale = np.full(14, self.cfg.action_scale)
        scale[5:9] = self.cfg.head_action_scale
        self._scale = scale
        self.look = np.zeros((self.n, 2))
        self.look_goal = np.zeros((self.n, 2))
        self.look_speed = np.ones(self.n)
        self.look_hold = np.zeros(self.n, np.int64)

    def action_scale_vec(self):
        return self._scale

    def _new_goal(self, ids) -> None:
        k, r, c = len(ids), self.rng, self.cfg
        self.look_goal[ids] = r.uniform(-1, 1, (k, 2))
        speed = r.uniform(*c.look_speed_range, k)
        self.look_speed[ids] = np.where(r.random(k) < 0.3, 100.0, speed)
        self.look_hold[ids] = r.integers(c.look_hold_range[0], c.look_hold_range[1], k)

    def _write_look(self, ids=slice(None)) -> None:
        self.command[ids, 1:3] = self.look[ids]
        self.command[ids, 3:] = 0.0

    def on_reset(self, ids) -> None:
        self.look[ids] = self.rng.uniform(-1, 1, (len(ids), 2))
        self._new_goal(ids)
        self._write_look(ids)

    def on_command(self, ids) -> None:
        self._write_look(ids)  # posture drew a new height; keep the look target

    def before_step(self) -> None:
        c = self.cfg
        rate = self.look_speed[:, None] * self.dt / np.array([c.look_yaw_max, c.look_pitch_max])
        self.look = self.look + np.clip(self.look_goal - self.look, -rate, rate)
        self.look_hold -= 1
        new = np.where(self.look_hold <= 0)[0]
        if len(new):
            self._new_goal(new)
        self._write_look()

    def rewards(self, action):
        r = super().rewards(action)
        c = self.cfg
        gaze = self.xmat[:, self.head_body] @ self.head_fwd
        feet_x = self.xmat[:, self.foot_bodies][..., 0].mean(1)
        yaw = np.arctan2(feet_x[:, 1], feet_x[:, 0]) + self.command[:, 1] * c.look_yaw_max
        pitch = self.command[:, 2] * c.look_pitch_max
        target = np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], 1)
        err = 1.0 - np.clip((gaze * target).sum(1), -1.0, 1.0)
        r["look"] = np.exp(-2.0 * err / c.look_sigma)
        return r


# ---------------------------------------------------------------- one leg
def oneleg_config() -> Config:
    c = posture_config()
    c.action_scale = 0.5
    c.command_resample_steps = 200
    c.lift_height = 0.03
    c.reward_scales.lift = 12.0
    c.push.magnitude_range = [0.05, 0.3]
    return c


class OneLeg(Posture):
    """Stand on one foot: cmd[1] = +1 lifts the left foot, -1 the right, 0 both down."""

    name = "oneleg"

    @classmethod
    def default_config(cls) -> Config:
        return oneleg_config()

    def sample_command(self, k: int) -> np.ndarray:
        r = self.rng
        side = r.choice([-1.0, 0.0, 1.0], k, p=[0.4, 0.2, 0.4])
        head = super().sample_command(k)[:, 3:] * (r.random((k, 1)) < 0.3)
        cmd = np.zeros((k, 7))
        cmd[:, 1] = side
        cmd[:, 3:] = head
        return cmd

    def rewards(self, action):
        r = super().rewards(action)
        side = self.command[:, 1]
        on = np.abs(side) > 0.5
        lifted = np.where(side > 0, 0, 1)  # contact order: left, right
        stance = 1 - lifted
        rows = np.arange(self.n)
        z = self.feet_pos[:, :, 2]
        height = np.clip((z[rows, lifted] - z[rows, stance]) / self.cfg.lift_height, 0.0, 1.0)
        up = ~self.contact[rows, lifted] & self.contact[rows, stance]
        r["lift"] = on * up * height
        for k in ("feet_air", "height", "hip_yaw_roll"):
            r[k] = r[k] * ~on
        return r


# ------------------------------------------------------------------- jump
def jump_config() -> Config:
    c = posture_config()
    c.action_scale = 1.0
    c.command_resample_steps = 150
    c.jump_height = 0.05
    c.reward_scales.air = 15.0
    c.reward_scales.jump_height = 15.0
    c.push.magnitude_range = [0.05, 0.3]
    return c


class Jump(Posture):
    """Hop with both feet off the floor when cmd[1] = 1."""

    name = "jump"

    @classmethod
    def default_config(cls) -> Config:
        return jump_config()

    def setup(self) -> None:
        super().setup()
        d = mujoco.MjData(self.model)
        d.qpos[:] = self.init_qpos
        d.ctrl[:] = self.default_actuator
        for _ in range(1000):
            mujoco.mj_step(self.model, d)
        self.stand_z = float(d.xpos[self.idx.torso_body][2])

    def sample_command(self, k: int) -> np.ndarray:
        cmd = np.zeros((k, 7))
        cmd[:, 1] = (self.rng.random(k) < 0.6).astype(float)
        return cmd

    def rewards(self, action):
        r = super().rewards(action)
        on = self.command[:, 1] > 0.5
        airborne = ~self.contact[:, 0] & ~self.contact[:, 1]
        rise = self.xpos[:, self.idx.torso_body, 2] - self.stand_z
        r["air"] = (on & airborne).astype(float)
        r["jump_height"] = on * airborne * np.clip(rise / self.cfg.jump_height, 0.0, 1.0)
        for k in ("feet_air", "height", "feet_slip", "hip_yaw_roll"):
            r[k] = r[k] * ~on
        return r
