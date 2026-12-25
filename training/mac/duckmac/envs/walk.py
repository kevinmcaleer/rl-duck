"""Walk: follow a joystick command (the Playground's joystick env + rl-duck M1/M6).

Command: [vx, vy, yaw rate, neck_pitch, head_pitch, head_yaw, head_roll].
Rewards as upstream: velocity tracking, imitation of the polynomial
reference gait, alive bonus, torque / action-rate / stand-still costs.

Variants (pick with --env):
  walk       upstream joystick + M1 (head commands move the head, real mass,
             wider randomization): what walk_m1 trained on.
  walk_m6    + tougher shoves every 3-6 s with pitch/roll kicks, 5% wrong
             foot-switch readings: what walk_m6b trained on.
"""

from __future__ import annotations

import numpy as np

from .. import sim
from ..config import Config
from ..refmotion import PolyReferenceMotion
from .base import DuckEnv, base_config

# Slices of a reference frame (see custom_rewards.reward_imitation)
REF_JOINT_POS = slice(0, 16)
REF_JOINT_VEL = slice(16, 32)
REF_CONTACTS = slice(32, 34)
REF_LINVEL = slice(34, 37)
REF_ANGVEL = slice(37, 40)


def walk_config() -> Config:
    c = base_config()
    c.reward_scales = Config.make(
        dict(
            tracking_lin_vel=2.5,
            tracking_ang_vel=6.0,
            torques=-1.0e-3,
            action_rate=-0.5,
            stand_still=-0.2,
            alive=20.0,
            imitation=1.0,
        )
    )
    c.tracking_sigma = 0.01
    c.lin_vel_x = [-0.15, 0.15]
    c.lin_vel_y = [-0.2, 0.2]
    c.ang_vel_yaw = [-1.0, 1.0]
    c.reference = "polynomial_coefficients.pkl"  # in the Playground's data folder
    return c


class Walk(DuckEnv):
    name = "walk"

    @classmethod
    def default_config(cls) -> Config:
        return walk_config()

    def setup(self) -> None:
        ref = self.cfg.reference
        path = ref if "/" in ref else sim.duck_dir(self.playground) / "data" / ref
        self.prm = PolyReferenceMotion(path)
        self.imitation_i = np.zeros(self.n, np.int64)
        self.phase = np.zeros((self.n, 2), np.float32)
        self.ref = np.zeros((self.n, self.prm.dims))

    def sample_command(self, k: int) -> np.ndarray:
        c, r = self.cfg, self.rng
        cmd = np.hstack(
            [
                r.uniform(*c.lin_vel_x, (k, 1)),
                r.uniform(*c.lin_vel_y, (k, 1)),
                r.uniform(*c.ang_vel_yaw, (k, 1)),
                self.head_command(k),
            ]
        )
        cmd[r.random(k) < 0.1] = 0.0
        return cmd

    def on_reset(self, ids: np.ndarray) -> None:
        self.imitation_i[ids] = 0
        self.phase[ids] = 0.0  # the Playground starts with phase (0, 0)
        self.ref[ids] = self.prm.get(self.command[ids], self.imitation_i[ids])

    def before_step(self) -> None:
        p = self.prm.nb_steps_in_period
        self.imitation_i = (self.imitation_i + 1) % p
        a = self.imitation_i / p * 2 * np.pi
        self.phase = np.stack([np.cos(a), np.sin(a)], axis=1).astype(np.float32)
        self.ref = self.prm.get(self.command, self.imitation_i)

    def policy_obs_phase(self) -> np.ndarray:
        return self.phase

    def extra_priv(self) -> list[np.ndarray]:
        return [self.phase]

    def rewards(self, action: np.ndarray) -> dict[str, np.ndarray]:
        c = self.cfg
        cmd = self.command
        moving = np.linalg.norm(cmd[:, :3], axis=1) > 0.01
        q, qd = self.servo_qpos(), self.servo_qvel()

        lv = self.local_linvel
        err_x = np.square(cmd[:, 0] - lv[:, 0])
        err_y = np.clip(np.abs(lv[:, 1] - cmd[:, 1]) - 0.1, 0.0, None)
        tracking_lin = np.exp(-(err_x + np.square(err_y)) / c.tracking_sigma)
        tracking_ang = np.exp(-np.square(cmd[:, 2] - self.gyro[:, 2]) / c.tracking_sigma)

        stand_still = (
            np.abs(q - self.default_actuator).sum(1) + np.abs(qd).sum(1)
        ) * ~moving

        return {
            "tracking_lin_vel": tracking_lin,
            "tracking_ang_vel": tracking_ang,
            "torques": np.square(self.actuator_force).sum(1),
            "action_rate": np.square(action - self.last_act).sum(1),
            "alive": np.ones(self.n),
            "imitation": self._imitation(q, qd) * moving,
            "stand_still": stand_still,
        }

    def _imitation(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        ref = self.ref
        v = self.idx.free_qvel
        base_lin = self.qvel[:, v : v + 3]
        base_ang = self.qvel[:, v + 3 : v + 6]
        legs = np.r_[0:5, 9:14]
        ref_legs = np.r_[0:5, 11:16]
        ref_q = ref[:, REF_JOINT_POS][:, ref_legs]
        ref_qd = ref[:, REF_JOINT_VEL][:, ref_legs]
        ref_lin, ref_ang = ref[:, REF_LINVEL], ref[:, REF_ANGVEL]
        ref_contact = ref[:, REF_CONTACTS] > 0.5
        return (
            np.exp(-8.0 * np.square(base_lin[:, :2] - ref_lin[:, :2]).sum(1))
            + np.exp(-8.0 * np.square(base_lin[:, 2] - ref_lin[:, 2]))
            + 0.5 * np.exp(-2.0 * np.square(base_ang[:, :2] - ref_ang[:, :2]).sum(1))
            + 0.5 * np.exp(-2.0 * np.square(base_ang[:, 2] - ref_ang[:, 2]))
            - 15.0 * np.square(q[:, legs] - ref_q).sum(1)
            - 1.0e-3 * np.square(qd[:, legs] - ref_qd).sum(1)
            + (self.contact == ref_contact).sum(1)
        )


class WalkM6(Walk):
    """Tougher walk for balance (rl-duck M6, balance.py)."""

    name = "walk_m6"

    @classmethod
    def default_config(cls) -> Config:
        c = walk_config()
        c.push.interval_range = [3.0, 6.0]
        c.push.kick_roll_pitch = [0.5, 1.0]
        c.noise.contact_flip = 0.05
        return c


# ------------------------------------------------------------- rough ground
class RoughWalk(WalkM6):
    """Walk on bumps, slopes and small steps (rl-duck training/rough, walk_m9).

    The ground is the 16 x 16 m height field rl-duck's make_terrain.py draws
    (same seed, so the same ground); ducks start anywhere on it.
    """

    name = "rough"

    @classmethod
    def default_config(cls) -> Config:
        c = WalkM6.default_config()
        c.task = "rough_terrain_backlash"
        c.terrain_seed = 0
        c.spawn_half = 7.0  # m
        return c

    def edit_spec(self, spec) -> None:
        import runpy

        maker = runpy.run_path(str(_RLDUCK_TRAINING / "rough" / "make_terrain.py"))
        h = maker["make_heights"](self.cfg.terrain_seed)
        size, z_max = maker["SIZE"], maker["Z_MAX"]
        hf = spec.hfields[0]
        hf.file = ""
        hf.nrow, hf.ncol = h.shape
        hf.size = [size, size, z_max, 0.1]
        # MuJoCo's image rows run from the top (+y); make_terrain saves h as an image
        hf.userdata = np.flipud(np.round(h / z_max * 255) / 255).astype(np.float32).ravel().tolist()

    def setup(self) -> None:
        super().setup()
        m = self.model
        nrow, ncol = int(m.hfield_nrow[0]), int(m.hfield_ncol[0])
        self.hf = np.asarray(m.hfield_data).reshape(nrow, ncol) * m.hfield_size[0][2]
        self.hf_half = np.array(m.hfield_size[0][:2])

    def ground_z(self, xy: np.ndarray) -> np.ndarray:
        """Ground height under points xy (..., 2), bilinear (row = y, column = x)."""
        nrow, ncol = self.hf.shape
        u = (xy[..., 0] / self.hf_half[0] + 1) / 2 * (ncol - 1)
        v = (xy[..., 1] / self.hf_half[1] + 1) / 2 * (nrow - 1)
        c0 = np.clip(np.floor(u).astype(int), 0, ncol - 2)
        r0 = np.clip(np.floor(v).astype(int), 0, nrow - 2)
        fu, fv = u - c0, v - r0
        h = self.hf
        return (h[r0, c0] * (1 - fu) * (1 - fv) + h[r0, c0 + 1] * fu * (1 - fv)
                + h[r0 + 1, c0] * (1 - fu) * fv + h[r0 + 1, c0 + 1] * fu * fv)

    def reset_pose(self, ids, qpos, qvel) -> None:
        super().reset_pose(ids, qpos, qvel)
        half = self.cfg.spawn_half
        xy = self.rng.uniform(-half, half, (len(ids), 2))
        foot = np.array([[0.06, 0.06], [0.06, -0.06], [-0.06, 0.06], [-0.06, -0.06], [0, 0]])
        z = self.ground_z(xy[:, None, :] + foot[None]).max(1)
        a = self.idx.free_qpos
        qpos[:, a : a + 2] += xy
        qpos[:, a + 2] += z + 0.002


# ---------------------------------------------------------------- big steps
class BigStep(WalkM6):
    """Bigger steps (rl-duck training/bigstep): the bigstep reference gait plus
    foot air-time and clearance rewards. Make the reference with
    training/bigstep/make_refs.sh and pass it with --set reference=/path/to/pkl.
    """

    name = "bigstep"

    @classmethod
    def default_config(cls) -> Config:
        c = WalkM6.default_config()
        c.reference = "polynomial_coefficients_bigstep.pkl"
        c.lin_vel_x = [-0.12, 0.2]
        c.reward_scales.imitation = 3.0
        c.reward_scales.feet_air_time = 60.0
        c.reward_scales.feet_clearance = 20.0
        c.air_time_min = 0.15
        c.air_time_max = 0.45
        c.clearance_target = 0.05
        return c

    def rewards(self, action):
        r = super().rewards(action)
        c = self.cfg
        moving = np.linalg.norm(self.command[:, :3], axis=1) > 0.01
        air_time = self.feet_air_time
        air = np.clip(air_time - c.air_time_min, -c.air_time_min, c.air_time_max - c.air_time_min)
        r["feet_air_time"] = (air * self.first_contact).sum(1) * moving
        foot_z = self.feet_pos[:, :, 2]
        lift = np.clip((self.swing_peak - foot_z) / c.clearance_target, 0.0, 1.0)
        long_step = air_time >= c.air_time_min
        r["feet_clearance"] = (lift * self.first_contact * long_step).sum(1) * moving
        return r


_RLDUCK_TRAINING = __import__("pathlib").Path(__file__).resolve().parents[3]
