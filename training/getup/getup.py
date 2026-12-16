"""Get-up task for Open Duck Mini V2: stand up from sitting or from a fall.

Built on the rl-duck sit env and its body-collision model
(task flat_terrain_backlash_body).

Every episode starts from a bank of resting states made on the CPU when the
env is built: the duck is dropped in one of four ways (sitting, face down, on
its back, on its side) with random joints and heading, then left to settle
for 2 s with its servos holding. The policy learns to get back to the walk's
home pose, upright and still. Nothing ends an episode except a NaN.

Action scale is 1.0 rad, as for sit.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.collision import geoms_colliding

from playground.common.rewards import cost_action_rate, cost_torques

from . import sit

START_KINDS = ["sitting", "face_down", "on_back", "on_side", "crouched"]


def default_config() -> config_dict.ConfigDict:
    cfg = sit.default_config()
    cfg.ppo_episode_length = 400  # 8 s
    cfg.bank_size = 512
    cfg.bank_seed = 0
    cfg.settle_seconds = 2.0
    cfg.start_kinds = list(START_KINDS)
    cfg.reward_config = config_dict.create(
        scales=config_dict.create(
            upright=3.0,
            com_height=4.0,
            pose=2.0,
            standing=4.0,
            feet_down=1.0,
            still=-0.5,
            torques=-1.0e-3,
            action_rate=-0.05,
            joint_vel=-1.0e-3,
        ),
        upright_sigma=0.2,
        pose_sigma=1.0,
    )
    return cfg


class GetUp(sit.Sit):
    def __init__(
        self,
        task: str = "flat_terrain_backlash_body",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)

    def _post_init(self) -> None:
        super()._post_init()
        m = self._mj_model
        d = mujoco.MjData(m)
        d.qpos[:] = m.keyframe("home").qpos
        mujoco.mj_kinematics(m, d)
        self._home_z = float(d.xpos[self._torso_body_id][2])
        mujoco.mj_comPos(m, d)
        self._home_com_z = float(d.subtree_com[self._torso_body_id][2])
        bank, kinds = make_start_bank(m, self._config)
        self._bank = jp.array(bank)
        self._bank_kind = jp.array(kinds)

    # ------------------------------------------------------------------ reset
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, pick = jax.random.split(rng)
        state = super().reset(rng)
        i = jax.random.randint(pick, (), 0, self._bank.shape[0])
        qpos = self._bank[i]
        joints = self.get_actuator_joints_qpos(qpos)
        data = mjx_env.init(
            self.mjx_model, qpos=qpos, qvel=jp.zeros(self.mjx_model.nv), ctrl=joints
        )
        info = state.info
        # Servo-speed limiting starts from where the joints are now.
        info["policy_targets"] = joints
        info["motor_targets"] = joints
        info["start_kind"] = self._bank_kind[i]
        contact = jp.array(
            [geoms_colliding(data, g, self._floor_geom_id) for g in self._feet_geom_id]
        )
        info["last_contact"] = contact
        obs = self._get_obs(data, info, contact)
        return state.replace(data=data, obs=obs, info=info)

    # ------------------------------------------------------------- measures
    def upright(self, data: mjx.Data) -> jax.Array:
        """1 when the trunk is level, falling off as it tips."""
        z_axis = self.get_gravity(data)  # the trunk's up axis in the world frame
        return jp.exp(
            -jp.sum(jp.square(z_axis[:2])) / self._config.reward_config.upright_sigma
        ) * (z_axis[2] > 0)

    def com_frac(self, data: mjx.Data) -> jax.Array:
        """Centre of mass height as a fraction of standing: rises on the way up."""
        return jp.clip(data.subtree_com[self._torso_body_id][2] / self._home_com_z, 0.0, 1.0)

    def height_frac(self, data: mjx.Data) -> jax.Array:
        return jp.clip(data.xpos[self._torso_body_id][2] / self._home_z, 0.0, 1.0)

    # ------------------------------------------------------------- rewards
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
        del metrics, first_contact, done
        c = self._config.reward_config
        qpos = self.get_actuator_joints_qpos(data.qpos)
        qvel = self.get_actuator_joints_qvel(data.qvel)
        up = self.upright(data)
        h = self.height_frac(data)
        pose = jp.exp(-jp.sum(jp.square(qpos - self._default_actuator)) / c.pose_sigma)
        standing = (up > 0.8) & (h > 0.92) & jp.all(contact)
        base_vel = data.qvel[self._floating_base_qvel_addr : self._floating_base_qvel_addr + 6]
        z_axis = self.get_gravity(data)
        return {
            # Dense terms first, so a duck lying flat still gets a gradient:
            # how far the trunk points up (0 upside down .. 1 level) and how
            # high the centre of mass is. (The trunk origin sits ~0.15 m up
            # when lying on the back, so it is no good as a height signal.)
            "upright": jp.square((z_axis[2] + 1.0) / 2.0),
            "com_height": jp.square(self.com_frac(data)),
            "pose": pose * up,
            "standing": standing.astype(jp.float32),
            "feet_down": jp.mean(contact.astype(jp.float32)) * up,
            # Only ask for stillness once standing, so it may thrash to get up.
            "still": jp.nan_to_num(jp.sum(jp.square(base_vel))) * standing,
            "torques": cost_torques(data.actuator_force),
            "action_rate": cost_action_rate(action, info["last_act"]),
            "joint_vel": jp.nan_to_num(jp.sum(jp.square(qvel))),
        }


def _quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def _axis_quat(axis, angle):
    out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(out, np.asarray(axis, float), angle)
    return out


def make_start_bank(m: mujoco.MjModel, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Drop the duck in random fallen and sitting poses and let it settle (CPU)."""
    rng = np.random.default_rng(cfg.bank_seed)
    d = mujoco.MjData(m)
    home = m.keyframe("home").qpos.copy()
    act_qadr = np.array([m.jnt_qposadr[j] for j in m.actuator_trnid[:, 0]])
    lo = np.array([m.jnt_range[j][0] for j in m.actuator_trnid[:, 0]])
    hi = np.array([m.jnt_range[j][1] for j in m.actuator_trnid[:, 0]])
    sit_legs = np.array(cfg.sit_legs)
    leg_idx = sit.LEG
    settle_steps = int(cfg.settle_seconds / m.opt.timestep)
    bank, kinds = [], []
    for i in range(cfg.bank_size):
        name = cfg.start_kinds[i % len(cfg.start_kinds)]
        kind = START_KINDS.index(name)
        q = home.copy()
        joints = home[act_qadr] + rng.uniform(-0.6, 0.6, len(act_qadr))
        if kind == 0:  # sitting: near the sit pose, upright to leaning back
            joints[leg_idx] = sit_legs + rng.uniform(-0.2, 0.2, len(leg_idx))
            tilt = _axis_quat([0, 1, 0], -rng.uniform(0.0, 1.1))
        elif kind == 1:  # face down
            tilt = _axis_quat([0, 1, 0], rng.uniform(1.2, 1.9))
        elif kind == 2:  # on its back, maybe rolled a little to one side
            tilt = _quat_mul(
                _axis_quat([1, 0, 0], rng.uniform(-0.4, 0.4)),
                _axis_quat([0, 1, 0], -rng.uniform(1.2, 1.9)),
            )
        elif kind == 3:  # on a side
            tilt = _axis_quat([1, 0, 0], rng.choice([-1, 1]) * rng.uniform(1.2, 1.9))
        else:  # crouched and wobbly, nearly up: teaches the last part
            joints = home[act_qadr] + rng.uniform(-0.3, 0.3, len(act_qadr))
            axis = rng.normal(size=3)
            tilt = _axis_quat(axis / np.linalg.norm(axis), rng.uniform(0.0, 0.5))
        joints = np.clip(joints, lo, hi)
        q[act_qadr] = joints
        yaw = _axis_quat([0, 0, 1], rng.uniform(-np.pi, np.pi))
        q[3:7] = _quat_mul(yaw, tilt)
        q[0:2] = 0.0
        q[2] = 0.3
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q
        d.ctrl[:] = joints
        for _ in range(settle_steps):
            mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            continue
        out = d.qpos.copy()
        out[0:2] = 0.0
        bank.append(out)
        kinds.append(kind)
    return np.array(bank, dtype=np.float32), np.array(kinds, dtype=np.int32)
