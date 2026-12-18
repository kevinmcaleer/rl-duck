"""Posture task for Open Duck Mini V2: crouch, stand tall, move the neck and head.

Built on the upstream `standing` env. The policy stands still while it
follows a body-height command and the four head commands, and keeps its
balance through random pushes.

Command (7 numbers, same slots as the walk so the runtime's observation code
is shared):
    [height, 0, 0, neck_pitch, head_pitch, head_yaw, head_roll]
height is -1 (deepest crouch) .. 0 (the walk's home pose) .. +1 (tallest).

Observation: the walk's 101-number layout, with the gait phase fixed at
(cos 0, sin 0) = (1, 0) because there is no gait.

Head commands are added to the head targets, rate-limited to servo speed,
exactly as in the rl-duck M1 walk and the Pi runtime.

Installed into a Playground clone by training/posture/install.py.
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

from playground.common.rewards import cost_action_rate, cost_orientation, cost_torques

from . import standing


def default_config() -> config_dict.ConfigDict:
    cfg = standing.default_config()
    cfg.max_motor_velocity = 5.24  # rad/s, as the walk
    # Trunk height above the feet, relative to the home pose (0.161 m).
    # The model's knee limit (1.57 rad) only allows a shallow crouch with the
    # feet kept flat under the body; tall keeps ~0.3 rad of knee bend.
    cfg.crouch_offset = -0.012  # m, at height command -1
    cfg.tall_offset = 0.028  # m, at height command +1
    cfg.head_yaw_range = [-1.5, 1.5]  # as the walk (standing used +/-2.7)
    cfg.command_resample_steps = 250  # 5 s per pose
    cfg.reward_config = config_dict.create(
        scales=config_dict.create(
            alive=20.0,
            height=8.0,
            head_pos=-2.0,
            orientation=-0.5,
            torques=-1.0e-3,
            action_rate=-0.375,
            feet_slip=-1.0,
            feet_air=-2.0,
            hip_yaw_roll=-0.5,
            joint_vel=-1.0e-3,
        ),
        height_sigma=0.0001,  # 1 cm error -> exp(-1) = 0.37
    )
    return cfg


# Actuator order: left leg 0-4, head 5-8 (neck_pitch, head_pitch, head_yaw,
# head_roll), right leg 9-13. Hip yaw and roll are 0, 1, 9, 10.
HIP_YAW_ROLL = np.array([0, 1, 9, 10])


class Posture(standing.Standing):
    def __init__(
        self,
        task: str = "flat_terrain",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)

    def _post_init(self) -> None:
        super()._post_init()
        # Home trunk height above the feet, measured once on the CPU model.
        d = mujoco.MjData(self._mj_model)
        d.qpos[:] = self._mj_model.keyframe("home").qpos
        mujoco.mj_kinematics(self._mj_model, d)
        feet_z = np.mean([d.site_xpos[s][2] for s in self._feet_site_id])
        self._home_height = float(d.xpos[self._torso_body_id][2] - feet_z)

    # ---------------------------------------------------------------- helpers
    def _trunk_height(self, data: mjx.Data) -> jax.Array:
        feet_z = jp.mean(data.site_xpos[self._feet_site_id][:, 2])
        return data.xpos[self._torso_body_id][2] - feet_z

    def _height_target(self, cmd: jax.Array) -> jax.Array:
        h = cmd[0]
        offset = jp.where(
            h >= 0, h * self._config.tall_offset, -h * self._config.crouch_offset
        )
        return self._home_height + offset

    # ------------------------------------------------------------------ reset
    def reset(self, rng: jax.Array) -> mjx_env.State:
        state = super().reset(rng)
        info = state.info
        info["motor_targets"] = self._default_actuator
        info["policy_targets"] = self._default_actuator
        info["head_offset"] = jp.zeros(4)
        contact = jp.array(
            [
                geoms_colliding(state.data, g, self._floor_geom_id)
                for g in self._feet_geom_id
            ]
        )
        obs = self._get_obs(state.data, info, contact)
        return state.replace(obs=obs, info=info)

    # ------------------------------------------------------------------- step
    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        state.info["imitation_i"] = 0
        state.info["current_reference_motion"] = jp.zeros(0)

        state.info["rng"], push1_rng, push2_rng, action_delay_rng = jax.random.split(
            state.info["rng"], 4
        )

        # Action delay.
        action_history = (
            jp.roll(state.info["action_history"], self._actuators)
            .at[: self._actuators]
            .set(action)
        )
        state.info["action_history"] = action_history
        action_idx = jax.random.randint(
            action_delay_rng,
            (1,),
            minval=self._config.noise_config.action_min_delay,
            maxval=self._config.noise_config.action_max_delay,
        )
        action_w_delay = action_history.reshape((-1, self._actuators))[action_idx[0]]

        # Pushes.
        push_theta = jax.random.uniform(push1_rng, maxval=2 * jp.pi)
        push_magnitude = jax.random.uniform(
            push2_rng,
            minval=self._config.push_config.magnitude_range[0],
            maxval=self._config.push_config.magnitude_range[1],
        )
        push = jp.array([jp.cos(push_theta), jp.sin(push_theta)])
        push *= (
            jp.mod(state.info["push_step"] + 1, state.info["push_interval_steps"]) == 0
        )
        push *= self._config.push_config.enable
        qvel = state.data.qvel
        qvel = qvel.at[
            self._floating_base_qvel_addr : self._floating_base_qvel_addr + 2
        ].set(
            push * push_magnitude
            + qvel[self._floating_base_qvel_addr : self._floating_base_qvel_addr + 2]
        )
        # Optional pitch/roll kick with each shove (push-proof standing uses it).
        kick_range = self._config.push_config.get("kick_roll_pitch", [0.0, 0.0])
        kick = jax.random.uniform(
            jax.random.fold_in(push1_rng, 7), (2,), minval=-1.0, maxval=1.0
        ) * jp.array(kick_range)
        hit = (
            jp.mod(state.info["push_step"] + 1, state.info["push_interval_steps"]) == 0
        ) * self._config.push_config.enable
        qvel = qvel.at[
            self._floating_base_qvel_addr + 3 : self._floating_base_qvel_addr + 5
        ].add(kick * hit)
        state = state.replace(data=state.data.replace(qvel=qvel))

        # Policy targets, limited to servo speed, then the head commands on top.
        max_step = self._config.max_motor_velocity * self.dt
        scale = getattr(self, "_action_scale_vec", self._config.action_scale)
        motor_targets = self._default_actuator + action_w_delay * scale
        prev = state.info["policy_targets"]
        motor_targets = jp.clip(motor_targets, prev - max_step, prev + max_step)
        state.info["policy_targets"] = motor_targets
        head_offset = state.info["head_offset"] + jp.clip(
            state.info["command"][3:] - state.info["head_offset"], -max_step, max_step
        )
        state.info["head_offset"] = head_offset
        motor_targets = motor_targets.at[5:9].add(head_offset)

        data = mjx_env.step(self.mjx_model, state.data, motor_targets, self.n_substeps)
        state.info["motor_targets"] = motor_targets

        contact = jp.array(
            [geoms_colliding(data, g, self._floor_geom_id) for g in self._feet_geom_id]
        )
        state.info["feet_air_time"] += self.dt

        obs = self._get_obs(data, state.info, contact)
        done = self._get_termination(data)

        rewards = self._get_reward(data, action, state.info, state.metrics, done, None, contact)
        rewards = {k: v * self._config.reward_config.scales[k] for k, v in rewards.items()}
        reward = jp.clip(sum(rewards.values()) * self.dt, 0.0, 10000.0)

        state.info["push"] = push
        state.info["step"] += 1
        state.info["push_step"] += 1
        state.info["last_last_last_act"] = state.info["last_last_act"]
        state.info["last_last_act"] = state.info["last_act"]
        state.info["last_act"] = action
        state.info["rng"], cmd_rng = jax.random.split(state.info["rng"])
        resample = state.info["step"] > self._config.command_resample_steps
        state.info["command"] = jp.where(
            resample, self.sample_command(cmd_rng), state.info["command"]
        )
        state.info["step"] = jp.where(done | resample, 0, state.info["step"])
        state.info["feet_air_time"] *= ~contact
        state.info["last_contact"] = contact

        for k, v in rewards.items():
            scale = self._config.reward_config.scales[k]
            if scale > 0:
                state.metrics[f"reward/{k}"] = v
            elif scale < 0:
                state.metrics[f"cost/{k}"] = -v
        state.metrics["swing_peak"] = jp.zeros(())

        done = done.astype(reward.dtype)
        return state.replace(data=data, obs=obs, reward=reward, done=done)

    # ---------------------------------------------------------------- obs
    def _get_obs(
        self, data: mjx.Data, info: dict[str, Any], contact: jax.Array
    ) -> mjx_env.Observation:
        base = super()._get_obs(data, info, contact)
        s = base["state"]
        # Upstream standing state: gyro 3, accel 3, command 7, q 14, qd 14,
        # 3 x last actions 42, contact 2 = 85. Insert the motor targets before
        # the contacts and add the fixed phase, as in the walk (101).
        motor_targets = info.get("motor_targets", self._default_actuator)
        state = jp.hstack([s[:83], motor_targets, s[83:85], jp.array([1.0, 0.0])])
        return {"state": state, "privileged_state": base["privileged_state"]}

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
        del metrics, first_contact
        cmd = info["command"]
        qpos = self.get_actuator_joints_qpos(data.qpos)
        qvel = self.get_actuator_joints_qvel(data.qvel)

        height_err = self._trunk_height(data) - self._height_target(cmd)
        head_target = self._default_actuator[5:9] + cmd[3:]
        feet_vel = data.sensordata[self._foot_linvel_sensor_adr]  # (2, 3)
        slip = jp.sum(jp.linalg.norm(feet_vel[:, :2], axis=-1) * contact)

        return {
            "alive": jp.array(1.0),
            "height": jp.exp(-jp.square(height_err) / self._config.reward_config.height_sigma),
            "head_pos": jp.nan_to_num(jp.sum(jp.square(qpos[5:9] - head_target))),
            "orientation": cost_orientation(self.get_gravity(data)),
            "torques": cost_torques(data.actuator_force),
            "action_rate": cost_action_rate(action, info["last_act"]),
            "feet_slip": jp.nan_to_num(slip),
            "feet_air": 2.0 - jp.sum(contact),
            "hip_yaw_roll": jp.sum(
                jp.abs(qpos[HIP_YAW_ROLL] - self._default_actuator[HIP_YAW_ROLL])
            ),
            "joint_vel": jp.nan_to_num(jp.sum(jp.square(qvel))),
        }

    # ------------------------------------------------------------- commands
    def sample_command(self, rng: jax.Array) -> jax.Array:
        r = jax.random.split(rng, 8)
        c = self._config
        f = c.head_range_factor

        def u(key, lo_hi, scale=1.0):
            return jax.random.uniform(key, minval=lo_hi[0] * scale, maxval=lo_hi[1] * scale)

        height = jax.random.uniform(r[0], minval=-1.0, maxval=1.0)
        # Often snap to the ends, so the extremes get practice.
        height = jp.where(jax.random.bernoulli(r[7], p=0.3), jp.sign(height), height)
        head = jp.hstack(
            [
                u(r[2], c.neck_pitch_range, f),
                u(r[3], c.head_pitch_range, f),
                u(r[4], c.head_yaw_range, f),
                u(r[5], c.head_roll_range, f),
            ]
        )
        # 20 % of the time keep the head still, 10 % everything at home.
        head = jp.where(jax.random.bernoulli(r[6], p=0.2), jp.zeros(4), head)
        cmd = jp.hstack([height, 0.0, 0.0, head])
        return jp.where(jax.random.bernoulli(r[1], p=0.1), jp.zeros(7), cmd)
