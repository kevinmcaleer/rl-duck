"""Sit, get up, roll over and fall safely (rl-duck training/sit, getup, rollover, safefall).

All four use the body-collision model (every link has a box the floor can
touch), an action scale of 1.0 rad so the legs reach big poses, no pushes,
and end an episode only on a NaN or the time limit.
"""

from __future__ import annotations

import mujoco
import numpy as np
from mujoco.batch import Batch

from ..config import Config
from .base import quat_mul
from .posture import HIP_YAW_ROLL, Posture, posture_config

HEAD_BOXES = (
    "head_assembly_box",
    "neck_yaw_assembly_box",
    "head_pitch_to_yaw_box",
    "neck_pitch_assembly_box",
)
LEG = np.array([2, 3, 4, 11, 12, 13])  # hip pitch, knee, ankle per side
FOOT_BODIES = ("foot_assembly", "foot_assembly_2")


# ------------------------------------------------------------------- sit
def sit_config() -> Config:
    c = posture_config()
    c.task = "flat_terrain_backlash"
    c.body_collision = True
    c.episode_length = 300  # 6 s: about 2 s to sit, then hold
    c.action_scale = 1.0
    c.push.enable = False
    c.lean_target = 0.85  # rad back from upright
    c.sit_legs = [-0.15, 0.75, 0.0, 0.15, 0.75, 0.0]
    c.lean_sigma = 0.05
    c.pose_sigma = 0.5
    c.reward_scales = Config.make(
        dict(
            seat=4.0,
            lean=4.0,
            soles=2.0,
            pose=1.0,
            head_contact=-6.0,
            body_vel=-0.1,
            torques=-1.0e-3,
            action_rate=-0.2,
            hip_yaw_roll=-0.5,
            joint_vel=-1.0e-3,
        )
    )
    return c


class Sit(Posture):
    """Sit on its bottom, lean back about 49 degrees, soles facing forward."""

    name = "sit"
    contact_geoms = ("trunk_assembly_box", *HEAD_BOXES)

    @classmethod
    def default_config(cls) -> Config:
        return sit_config()

    def setup(self) -> None:
        super().setup()
        self.bind_xmat()
        m = self.model
        self.foot_bodies = np.array([m.body(b).id for b in FOOT_BODIES])
        d = mujoco.MjData(m)
        d.qpos[:] = self.init_qpos
        mujoco.mj_kinematics(m, d)
        # each sole's normal in its foot's frame: what points down at home
        self.sole_local = np.array(
            [d.xmat[b].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0]) for b in self.foot_bodies]
        )
        self.sit_legs = np.array(self.cfg.sit_legs)

    def sample_command(self, k: int) -> np.ndarray:
        return np.zeros((k, 7))

    def termination(self) -> np.ndarray:
        return np.zeros(self.n, bool)

    def trunk_x(self) -> np.ndarray:
        return self.xmat[:, self.idx.torso_body, :, 0]

    def lean_back(self) -> np.ndarray:
        return np.arcsin(np.clip(self.trunk_x()[:, 2], -1.0, 1.0))

    def heading(self) -> np.ndarray:
        x = self.trunk_x().copy()
        x[:, 2] = 0.0
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)

    def sole_forward(self) -> np.ndarray:
        mats = self.xmat[:, self.foot_bodies]  # (n, 2, 3, 3)
        normals = np.einsum("nbij,bj->nbi", mats, self.sole_local)
        return np.einsum("nbi,ni->nb", normals, self.heading())

    def head_hit(self) -> np.ndarray:
        return np.any([self.touching(g) for g in HEAD_BOXES], axis=0)

    def rewards(self, action: np.ndarray) -> dict[str, np.ndarray]:
        c = self.cfg
        q, qd = self.servo_qpos(), self.servo_qvel()
        v = self.idx.free_qvel
        return {
            "seat": self.touching("trunk_assembly_box").astype(float),
            "lean": np.exp(-np.square(self.lean_back() - c.lean_target) / c.lean_sigma),
            "soles": np.clip(self.sole_forward(), 0.0, 1.0).mean(1),
            "pose": np.exp(-np.square(q[:, LEG] - self.sit_legs).sum(1) / c.pose_sigma),
            "head_contact": self.head_hit().astype(float),
            "body_vel": np.square(self.qvel[:, v : v + 6]).sum(1),
            "torques": np.square(self.actuator_force).sum(1),
            "action_rate": np.square(action - self.last_act).sum(1),
            "hip_yaw_roll": np.abs(q[:, HIP_YAW_ROLL] - self.default_actuator[HIP_YAW_ROLL]).sum(1),
            "joint_vel": np.square(qd).sum(1),
        }


# ---------------------------------------------------------------- get up
START_KINDS = ["sitting", "face_down", "on_back", "on_side", "crouched"]


def getup_config() -> Config:
    c = sit_config()
    c.episode_length = 400  # 8 s
    c.bank_size = 2048
    c.bank_seed = 0
    c.settle_seconds = 2.0
    c.start_kinds = list(START_KINDS)
    c.upright_sigma = 0.2
    c.pose_sigma = 1.0
    c.reward_scales = Config.make(
        dict(
            upright=3.0,
            com_height=4.0,
            pose=2.0,
            standing=4.0,
            feet_down=1.0,
            still=-0.5,
            torques=-1.0e-3,
            action_rate=-0.05,
            joint_vel=-1.0e-3,
        )
    )
    return c


class GetUp(Sit):
    """Stand up from sitting, face down, on the back, on a side, or crouched."""

    name = "getup"

    @classmethod
    def default_config(cls) -> Config:
        return getup_config()

    def setup(self) -> None:
        super().setup()
        m = self.model
        self._subtree_com = self.batch.bind("subtree_com")
        d = mujoco.MjData(m)
        d.qpos[:] = self.init_qpos
        mujoco.mj_kinematics(m, d)
        self.home_z = float(d.xpos[self.idx.torso_body][2])
        mujoco.mj_comPos(m, d)
        self.home_com_z = float(d.subtree_com[self.idx.torso_body][2])
        self.bank, self.bank_kind = make_start_bank(self, self.cfg)
        self.start_kind = np.zeros(self.n, np.int64)

    def reset_pose(self, ids, qpos, qvel) -> None:
        i = self.rng.integers(0, len(self.bank), len(ids))
        qpos[:] = self.bank[i]
        qvel[:] = 0.0
        self.start_kind[ids] = self.bank_kind[i]

    def on_reset(self, ids) -> None:
        super().on_reset(ids)
        joints = self.qpos[ids][:, self.idx.act_qpos]
        self.policy_targets[ids] = joints  # servo-speed limit starts where the joints are
        self.motor_targets[ids] = joints

    def reset(self, ids) -> None:
        super().reset(ids)
        if len(ids):
            self.last_contact[ids] = self.contact[ids]

    def upright_factor(self) -> np.ndarray:
        up = self.up
        return np.exp(-np.square(up[:, :2]).sum(1) / self.cfg.upright_sigma) * (up[:, 2] > 0)

    def rewards(self, action: np.ndarray) -> dict[str, np.ndarray]:
        c = self.cfg
        q, qd = self.servo_qpos(), self.servo_qvel()
        up = self.upright_factor()
        h = np.clip(self.xpos[:, self.idx.torso_body, 2] / self.home_z, 0.0, 1.0)
        com = np.clip(self._subtree_com[:, self.idx.torso_body, 2] / self.home_com_z, 0.0, 1.0)
        pose = np.exp(-np.square(q - self.default_actuator).sum(1) / c.pose_sigma)
        standing = (up > 0.8) & (h > 0.92) & self.contact.all(1)
        v = self.idx.free_qvel
        return {
            "upright": np.square((self.up[:, 2] + 1.0) / 2.0),
            "com_height": np.square(com),
            "pose": pose * up,
            "standing": standing.astype(float),
            "feet_down": self.contact.mean(1) * up,
            "still": np.square(self.qvel[:, v : v + 6]).sum(1) * standing,
            "torques": np.square(self.actuator_force).sum(1),
            "action_rate": np.square(action - self.last_act).sum(1),
            "joint_vel": np.square(qd).sum(1),
        }


# ------------------------------------------------------- gentle get up
# Mirror signs: a left-leg joint equals sign * the same right-leg joint when
# the two legs mirror each other (hip yaw, hip roll, hip pitch flip; knee and
# ankle don't).
MIRROR = np.array([-1.0, -1.0, -1.0, 1.0, 1.0])
LEFT, RIGHT = np.arange(0, 5), np.arange(9, 14)
NECK_HEAD = np.arange(5, 9)


def getup_gentle_config() -> Config:
    c = getup_config()
    c.episode_length = 600  # 12 s: room to roll off its back, then stand
    # On its back twice as often as the rest: the old get-up only managed 6% there.
    c.start_kinds = ["sitting", "face_down", "on_back", "on_back", "on_side", "crouched"]
    c.bank_seed = 2
    # Kev's knees reach about +-104 deg (calibrated end stops, 2026-12-31); the
    # model stops them at +-90. 1.75 rad (100 deg) keeps 4 deg off the real stops.
    c.knee_limit = 1.75  # rad, 0 = keep the model's
    c.limit_margin = 0.15  # rad from a joint's end stop where "contorted" starts
    c.soft_torque = 1.5  # Nm per servo; above this costs extra (stall is ~3.35)
    # Penalties fade in over this many control steps of all ducks together
    # (~25M env steps at 8192 ducks): first learn to get up, then learn to do it nicely.
    c.penalty_ramp_steps = 25_000_000
    c.reward_scales = Config.make(
        dict(
            # what it is for: the old get-up's terms
            upright=3.0,
            com_height=4.0,
            pose=2.0,
            standing=4.0,
            feet_down=1.0,
            off_back=2.0,  # forward axis not pointing up: no separate roll-over needed
            still=-0.5,
            # how it does it (scaled by the ramp)
            torques=-0.02,  # sum of torque^2: battery current
            peak_torque=-0.3,  # torque above soft_torque: brownouts, stalls
            joint_vel=-0.01,
            action_rate=-0.3,
            near_limit=-1.0,  # joints jammed against their end stops: the contorted look
            hip_yaw_roll=-0.5,  # splayed or twisted legs
            asymmetry=-0.5,  # legs not mirroring each other, once mostly upright
            head_move=-1.0,  # neck and head away from home: spare the neck
            head_contact=-3.0,
        )
    )
    return c


PENALTIES = ("torques", "peak_torque", "joint_vel", "action_rate", "near_limit",
             "hip_yaw_roll", "asymmetry", "head_move", "head_contact")


class GentleGetUp(GetUp):
    """Get up from any position, on its back too, without thrashing.

    The old get-up's rewards plus: a reward for being off its back (so one
    policy rolls over and stands, no hand-over to roll-over), and costs for
    what made the old one look contorted and pull a lot of current: joints
    at their end stops, splayed hips, legs that don't mirror each other,
    high and peak torque, fast joints, jerky actions, and moving or hitting
    the head. The costs fade in (penalty_ramp_steps) so it first finds a
    way up. Train it fresh, or --from getup_m4b to keep what that learned.
    """

    name = "getup_gentle"

    @classmethod
    def default_config(cls) -> Config:
        return getup_gentle_config()

    def edit_spec(self, spec) -> None:
        super().edit_spec(spec)
        k = self.cfg.knee_limit
        if k:
            for name in ("left_knee", "right_knee"):
                spec.joint(name).range = [-k, k]
                spec.actuator(name).ctrlrange = [-k, k]

    def setup(self) -> None:
        super().setup()
        m = self.model
        joint_ids = [m.joint(n).id for n in self.idx.actuator_names]
        self.q_lo, self.q_hi = m.jnt_range[joint_ids].T.copy()
        self.control_steps = 0

    def penalty_ramp(self) -> float:
        ramp = self.cfg.penalty_ramp_steps
        return 1.0 if ramp <= 0 else min(1.0, self.control_steps * self.n / ramp)

    def rewards(self, action: np.ndarray) -> dict[str, np.ndarray]:
        self.control_steps += 1
        c = self.cfg
        terms = super().rewards(action)
        q = self.servo_qpos()
        tau = np.abs(self.actuator_force)
        up = self.upright_factor()
        margin = c.limit_margin
        over = (np.clip(self.q_lo + margin - q, 0.0, None) + np.clip(q - (self.q_hi - margin), 0.0, None)) / margin
        terms.update(
            off_back=1.0 - np.clip(self.trunk_x()[:, 2], 0.0, 1.0),
            peak_torque=np.square(np.clip(tau - c.soft_torque, 0.0, None)).sum(1),
            near_limit=np.square(over).sum(1),
            hip_yaw_roll=np.abs(q[:, HIP_YAW_ROLL] - self.default_actuator[HIP_YAW_ROLL]).sum(1),
            asymmetry=np.square(q[:, LEFT] - MIRROR * q[:, RIGHT]).sum(1) * up,
            head_move=np.abs(q[:, NECK_HEAD] - self.default_actuator[NECK_HEAD]).sum(1),
            head_contact=self.head_hit().astype(float),
        )
        k = self.penalty_ramp()
        if k < 1.0:
            for name in PENALTIES:
                terms[name] = terms[name] * k
        return terms


def _axis_quat(axis, angle) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(out, np.asarray(axis, float), float(angle))
    return out


def make_start_bank(env, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Drop the duck in random fallen and sitting poses and let them settle, all at once."""
    m = env.model
    rng = np.random.default_rng(cfg.bank_seed)
    home = env.init_qpos
    act_q = env.idx.act_qpos
    joint_ids = [m.joint(n).id for n in env.idx.actuator_names]
    lo, hi = m.jnt_range[joint_ids].T
    sit_legs = np.array(cfg.sit_legs)
    qs, ctrls, kinds = [], [], []
    for i in range(cfg.bank_size):
        kind = START_KINDS.index(cfg.start_kinds[i % len(cfg.start_kinds)])
        q = home.copy()
        joints = home[act_q] + rng.uniform(-0.6, 0.6, len(act_q))
        if kind == 0:  # sitting: near the sit pose, upright to leaning back
            joints[LEG] = sit_legs + rng.uniform(-0.2, 0.2, len(LEG))
            tilt = _axis_quat([0, 1, 0], -rng.uniform(0.0, 1.1))
        elif kind == 1:  # face down
            tilt = _axis_quat([0, 1, 0], rng.uniform(1.2, 1.9))
        elif kind == 2:  # on its back, maybe rolled a little
            tilt = quat_mul(
                _axis_quat([1, 0, 0], rng.uniform(-0.4, 0.4))[None],
                _axis_quat([0, 1, 0], -rng.uniform(1.2, 1.9))[None],
            )[0]
        elif kind == 3:  # on a side
            tilt = _axis_quat([1, 0, 0], rng.choice([-1, 1]) * rng.uniform(1.2, 1.9))
        else:  # crouched and wobbly, nearly up
            joints = home[act_q] + rng.uniform(-0.3, 0.3, len(act_q))
            axis = rng.normal(size=3)
            tilt = _axis_quat(axis / np.linalg.norm(axis), rng.uniform(0.0, 0.5))
        joints = np.clip(joints, lo, hi)
        q[act_q] = joints
        yaw = _axis_quat([0, 0, 1], rng.uniform(-np.pi, np.pi))
        q[3:7] = quat_mul(yaw[None], tilt[None])[0]
        q[0:2] = 0.0
        q[2] = 0.3
        qs.append(q)
        ctrls.append(joints)
        kinds.append(kind)
    b = Batch(m, len(qs))
    b.reset()
    b.bind("qpos")[:] = np.array(qs)
    b.bind("ctrl")[:] = np.array(ctrls)
    b.forward()
    b.step(nstep=int(cfg.settle_seconds / m.opt.timestep))
    out = b.bind("qpos").copy()
    ok = np.isfinite(out).all(1)
    out[:, 0:2] = 0.0
    return out[ok], np.array(kinds)[ok]


# -------------------------------------------------------------- roll over
ROLLED = 0.3  # forward axis z below this counts as off its back


def rollover_config() -> Config:
    c = getup_config()
    c.episode_length = 300
    c.start_kinds = ["on_back"]
    c.bank_seed = 1
    c.reward_scales = Config.make(
        dict(roll=4.0, rolled=4.0, torques=-1.0e-3, action_rate=-0.05, joint_vel=-1.0e-3)
    )
    return c


class Rollover(GetUp):
    """Roll from its back onto its front (get-up then takes over)."""

    name = "rollover"

    @classmethod
    def default_config(cls) -> Config:
        return rollover_config()

    def rewards(self, action: np.ndarray) -> dict[str, np.ndarray]:
        f = self.trunk_x()[:, 2]  # +1 on its back, -1 face down
        return {
            "roll": (1.0 - f) / 2.0,
            "rolled": (f < ROLLED).astype(float),
            "torques": np.square(self.actuator_force).sum(1),
            "action_rate": np.square(action - self.last_act).sum(1),
            "joint_vel": np.square(self.servo_qvel()).sum(1),
        }


# ------------------------------------------------------------- safe fall
def safefall_config() -> Config:
    c = sit_config()
    c.episode_length = 150  # 3 s
    c.tilt_range = [0.1, 0.45]
    c.spin_range = [1.5, 3.5]
    c.reward_scales = Config.make(
        dict(
            head_contact=-10.0,
            head_high=1.0,
            fall_speed=-2.0,
            spin=-0.05,
            torques=-1.0e-3,
            action_rate=-0.05,
            joint_vel=-1.0e-3,
        )
    )
    return c


class SafeFall(Sit):
    """Start tipping over with a spin; keep the head off the floor."""

    name = "safefall"

    @classmethod
    def default_config(cls) -> Config:
        return safefall_config()

    def setup(self) -> None:
        super().setup()
        self.head_body = self.model.body("head_assembly").id
        d = mujoco.MjData(self.model)
        d.qpos[:] = self.init_qpos
        mujoco.mj_kinematics(self.model, d)
        self.home_head_z = float(d.xpos[self.head_body][2])

    def reset_pose(self, ids, qpos, qvel) -> None:
        super().reset_pose(ids, qpos, qvel)
        k, c, r = len(ids), self.cfg, self.rng
        a, v = self.idx.free_qpos, self.idx.free_qvel
        root = qpos[:, a : a + 3].copy()
        pivot = root.copy()
        pivot[:, 2] = 0.0
        fall_dir = r.uniform(0, 2 * np.pi, k)
        axis = np.stack([-np.sin(fall_dir), np.cos(fall_dir), np.zeros(k)], axis=1)
        tilt = r.uniform(*c.tilt_range, k)
        spin = r.uniform(*c.spin_range, k)
        q_tilt = np.concatenate([np.cos(tilt / 2)[:, None], axis * np.sin(tilt / 2)[:, None]], 1)
        new_root = pivot + quat_rotate(q_tilt, root - pivot)
        new_root[:, 2] += 0.06 * np.sin(tilt)
        quat = quat_mul(q_tilt, qpos[:, a + 3 : a + 7])
        qpos[:, a : a + 3] = new_root
        qpos[:, a + 3 : a + 7] = quat
        omega = axis * spin[:, None]
        qvel[:, v : v + 3] = np.cross(omega, new_root - pivot)
        qvel[:, v + 3 : v + 6] = quat_rotate(quat * np.array([1, -1, -1, -1]), omega)

    def rewards(self, action: np.ndarray) -> dict[str, np.ndarray]:
        v = self.idx.free_qvel
        down = np.clip(-self.qvel[:, v + 2], 0.0, None)
        return {
            "head_contact": self.head_hit().astype(float),
            "head_high": np.clip(self.xpos[:, self.head_body, 2] / self.home_head_z, 0.0, 1.0),
            "fall_speed": np.square(down),
            "spin": np.square(self.qvel[:, v + 3 : v + 6]).sum(1),
            "torques": np.square(self.actuator_force).sum(1),
            "action_rate": np.square(action - self.last_act).sum(1),
            "joint_vel": np.square(self.servo_qvel()).sum(1),
        }


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (n, 3) by unit quaternions q (n, 4)."""
    w, u = q[:, :1], q[:, 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)
