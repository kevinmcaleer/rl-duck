"""Batched Open Duck Mini env: N ducks in one mujoco.batch.Batch, all state in NumPy.

This is the CPU counterpart of the Playground's MJX envs (joystick.py,
standing.py and the rl-duck envs built on them). The pieces every duck task
shares live here:

- action delay (0-2 control steps), servo-speed limit on the targets, head
  commands added to the head targets (rl-duck M1, as the Pi runtime does);
- random shoves to the trunk, optionally with pitch/roll kicks (rl-duck M6);
- observation noise and the 101-number policy observation;
- domain randomization (floor friction, joint friction and armature, trunk
  COM, masses, servo kp), drawn again for every new episode;
- episodes with fall termination and a time limit, reset per duck.

Physics timing matches MJX: each control step runs n_substeps mj_step calls,
and sensors/positions describe the state before the last substep.

A task subclass sets default_config(), and overrides sample_command(),
policy_obs_phase(), rewards() and, if it needs to, reset_pose(), termination()
and the hooks before_step() / after_physics().
"""

from __future__ import annotations

from typing import Optional

import mujoco
import numpy as np
from mujoco.batch import Batch

from .. import sim
from ..config import Config
from ..servo import ServoModel, default_servo_config

# Actuator order: left leg 0-4, head 5-8 (neck_pitch, head_pitch, head_yaw,
# head_roll), right leg 9-13.
HEAD = slice(5, 9)
LEFT_LEG = slice(0, 5)
RIGHT_LEG = slice(9, 14)


def base_config() -> Config:
    return Config.make(
        dict(
            task="flat_terrain_backlash",
            real_mass=True,  # rl-duck M1: trunk +77.5 g
            ctrl_dt=0.02,
            sim_dt=0.002,
            episode_length=1000,
            action_scale=0.25,
            dof_vel_scale=0.05,
            max_motor_velocity=5.24,  # rad/s
            head_commands_move_head=True,  # rl-duck M1
            command_resample_steps=500,
            noise=dict(
                level=1.0,
                action_max_delay=3,  # delay is 0 .. max-1 control steps
                hip_pos=0.03,
                knee_pos=0.05,
                ankle_pos=0.08,
                joint_vel=2.5,
                gyro=0.1,
                accelerometer=0.05,
                contact_flip=0.0,  # chance a foot switch reads wrong (M6: 0.05)
            ),
            push=dict(
                enable=True,
                interval_range=[5.0, 10.0],
                magnitude_range=[0.1, 1.0],
                kick_roll_pitch=[0.0, 0.0],  # rad/s (M6: [0.5, 1.0])
            ),
            randomize=dict(
                enable=True,
                floor_friction=[0.5, 1.0],
                frictionloss_scale=[0.9, 1.1],
                armature_scale=[1.0, 1.05],
                com_offset=[0.08, 0.05, 0.05],  # m, +/- per axis (M1: x +/-8 cm)
                mass_scale=[0.9, 1.1],
                trunk_extra_mass=[-0.1, 0.1],
                kp_scale=[0.8, 1.2],  # M1 (upstream 0.9-1.1)
            ),
            servo=default_servo_config(),  # servo.model=real: voltage, battery sag, load friction
            reset_qvel=0.05,  # base velocity noise at reset, m/s and rad/s
            reward_scales=dict(alive=20.0),
            neck_pitch_range=[-0.34, 1.1],
            head_pitch_range=[-0.78, 0.78],
            head_yaw_range=[-1.5, 1.5],
            head_roll_range=[-0.5, 0.5],
            head_range_factor=1.0,
        )
    )


class DuckEnv:
    name = "base"
    obs_size = 101
    action_size = 14
    contact_geoms: tuple[str, ...] = ()  # extra geoms whose floor contact is sensed

    @classmethod
    def default_config(cls) -> Config:
        return base_config()

    def __init__(
        self,
        num_envs: int,
        config: Optional[Config] = None,
        playground=None,
        seed: int = 0,
        nthread: int = 0,
    ) -> None:
        self.cfg = config if config is not None else self.default_config()
        self.n = num_envs
        self.rng = np.random.default_rng(seed)
        self.playground = sim.find_playground(playground)
        spec = sim.build_spec(
            self.playground, self.cfg.task, self.cfg.real_mass, self.cfg.get("body_collision", False)
        )
        for geom in self.contact_geoms:
            sim.add_floor_contact(spec, geom)
        self.edit_spec(spec)
        self.model = spec.compile()
        self.model.opt.timestep = self.cfg.sim_dt
        self.dt = self.cfg.ctrl_dt
        self.n_substeps = int(round(self.cfg.ctrl_dt / self.cfg.sim_dt))
        self.idx = sim.DuckIndex(self.model)
        self.default_actuator = self.model.keyframe("home").ctrl.copy()
        self.init_qpos = self.model.keyframe("home").qpos.copy()

        self.batch = Batch(self.model, num_envs, nthread=nthread)
        b = self.batch
        self.qpos = b.bind("qpos")
        self.qvel = b.bind("qvel")
        self.ctrl = b.bind("ctrl")
        self.sensordata = b.bind("sensordata")
        self.actuator_force = b.bind("actuator_force")
        self.xpos = b.bind("xpos")
        self._s = {
            name: self.idx.sensor(name)
            for name in (
                "gyro", "accelerometer", "upvector", "local_linvel", "global_angvel",
                "orientation", "left_foot_global_linvel", "right_foot_global_linvel",
                "left_foot_pos", "right_foot_pos",
            )
        }
        self._contact_adr = [self.idx.sensor(g + "_floor").start for g in sim.FEET_GEOMS]

        # Observation noise per actuator, as the Playground (head joints: none)
        q_noise = np.zeros(self.model.nu)
        for i, name in enumerate(self.idx.actuator_names):
            if "_hip" in name:
                q_noise[i] = self.cfg.noise.hip_pos
            elif "_knee" in name:
                q_noise[i] = self.cfg.noise.knee_pos
            elif "_ankle" in name:
                q_noise[i] = self.cfg.noise.ankle_pos
        self.q_noise = q_noise

        self.servo = None
        if self.cfg.get("servo") and self.cfg.servo.model == "real":
            self.servo = ServoModel(self.batch, self.model, self.idx.act_qvel, self.cfg.servo, self.rng)
            if self.cfg.servo.amps_cost:
                self.cfg.reward_scales["battery_amps"] = -abs(self.cfg.servo.amps_cost)
        elif self.cfg.get("servo") and self.cfg.servo.model != "playground":
            raise ValueError(f"servo.model is {self.cfg.servo.model!r}: use 'real' or 'playground'")
        self.browned_out = np.zeros(num_envs, bool)
        self._setup_randomization()
        self.setup()

        n, nu = self.n, self.model.nu
        self.command = np.zeros((n, 7))
        self.last_act = np.zeros((n, nu))
        self.last_last_act = np.zeros((n, nu))
        self.last_last_last_act = np.zeros((n, nu))
        self.motor_targets = np.tile(self.default_actuator, (n, 1))
        self.policy_targets = np.tile(self.default_actuator, (n, 1))
        self.head_offset = np.zeros((n, 4))
        self.action_history = np.zeros((n, max(1, self.cfg.noise.action_max_delay), nu))
        self.feet_air_time = np.zeros((n, 2))
        self.last_contact = np.zeros((n, 2), bool)
        self.swing_peak = np.zeros((n, 2))
        self.contact = np.zeros((n, 2), bool)
        self.step_count = np.zeros(n, np.int64)  # steps since the command was drawn
        self.push_step = np.zeros(n, np.int64)
        self.push_interval = np.ones(n, np.int64)
        self.episode_step = np.zeros(n, np.int64)
        self.episode_return = np.zeros(n)
        self.obs = np.zeros((n, self.obs_size), np.float32)
        self.priv = None
        self.reset(np.arange(n))

    # ------------------------------------------------------------ hooks
    def edit_spec(self, spec: mujoco.MjSpec) -> None:
        """Change the model before it is compiled (extra collision boxes, terrain)."""

    def setup(self) -> None:
        """Task-specific constants and per-duck state, before the first reset."""

    def sample_command(self, k: int) -> np.ndarray:
        return np.zeros((k, 7))

    def reset_pose(self, ids: np.ndarray, qpos: np.ndarray, qvel: np.ndarray) -> None:
        """Starting pose for ducks ids: edit qpos (k, nq) and qvel (k, nv) in place."""
        k = len(ids)
        f = self.idx.free_qpos
        qpos[:, f : f + 2] += self.rng.uniform(-0.05, 0.05, (k, 2))
        yaw = self.rng.uniform(-3.14, 3.14, k)
        qpos[:, f + 3 : f + 7] = quat_mul(qpos[:, f + 3 : f + 7], yaw_quat(yaw))
        a = self.idx.act_qpos
        qpos[:, a] *= self.rng.uniform(0.5, 1.5, (k, len(a)))
        v = self.idx.free_qvel
        r = self.cfg.reset_qvel
        qvel[:, v : v + 6] = self.rng.uniform(-r, r, (k, 6))

    def on_reset(self, ids: np.ndarray) -> None:
        """Task-specific per-duck state at reset."""

    def before_step(self) -> None:
        """Called at the start of step(), before the action is applied."""

    def after_physics(self) -> None:
        """Called after the physics step, before observations and rewards."""

    def policy_obs_phase(self) -> np.ndarray:
        """The last two observation numbers (gait phase; posture tasks use (1, 0))."""
        out = np.zeros((self.n, 2), np.float32)
        out[:, 0] = 1.0
        return out

    def rewards(self, action: np.ndarray) -> dict[str, np.ndarray]:
        return {"alive": np.ones(self.n)}

    def termination(self) -> np.ndarray:
        return self.up[:, 2] < 0.0

    def extra_priv(self) -> list[np.ndarray]:
        return []

    # --------------------------------------------------------- randomization
    def _setup_randomization(self) -> None:
        m, r = self.model, self.cfg.randomize
        self._rand = bool(r.enable)
        if not self._rand and self.servo is None:
            return
        b = self.batch
        self._fl_dofs = np.where(m.dof_frictionloss > 0)[0]  # servo joints (not backlash)
        self._fl0 = m.dof_frictionloss.copy()
        self._arm0 = m.dof_armature.copy()
        self._ipos0 = m.body_ipos.copy()
        self._mass0 = m.body_mass.copy()
        self._kp0 = m.actuator_gainprm[:, 0].copy()
        self._fric = b.expand("geom_friction")
        self._fl = b.expand("dof_frictionloss")
        self._arm = b.expand("dof_armature")
        self._ipos = b.expand("body_ipos")
        self._mass = b.expand("body_mass")
        self._gain = b.expand("actuator_gainprm")
        self._bias = b.expand("actuator_biasprm")

    def _randomize(self, ids: np.ndarray) -> None:
        if not self._rand:
            if self.servo is not None:
                self.servo.randomize(ids, 1.0, 1.0, 1.0, enable=False)
                self.batch.set_const(ids)
            return
        r, k, rng = self.cfg.randomize, len(ids), self.rng
        floor, torso = self.idx.floor_geom, self.idx.torso_body
        self._fric[ids, floor, 0] = rng.uniform(*r.floor_friction, k)
        d = self._fl_dofs
        fl_scale = rng.uniform(*r.frictionloss_scale, (k, len(d)))
        arm_scale = rng.uniform(*r.armature_scale, (k, len(d)))
        self._fl[np.ix_(ids, d)] = self._fl0[d] * fl_scale
        self._arm[np.ix_(ids, d)] = self._arm0[d] * arm_scale
        com = np.asarray(r.com_offset)
        self._ipos[ids] = self._ipos0
        self._ipos[ids, torso] += rng.uniform(-com, com, (k, 3))
        mass = self._mass0 * rng.uniform(*r.mass_scale, (k, self.model.nbody))
        mass[:, torso] += rng.uniform(*r.trunk_extra_mass, k)
        self._mass[ids] = mass
        kp_scale = rng.uniform(*r.kp_scale, (k, self.model.nu))
        kp = self._kp0 * kp_scale
        self._gain[ids, :, 0] = kp
        self._bias[ids, :, 1] = -kp
        if self.servo is not None:  # the servo model sets gains, friction, damping and armature
            self.servo.randomize(ids, kp_scale, fl_scale, arm_scale, enable=True)
        self.batch.set_const(ids)

    # ------------------------------------------------------------------ reset
    def reset(self, ids: np.ndarray) -> None:
        if len(ids) == 0:
            return
        k = len(ids)
        self._randomize(ids)
        self.batch.reset(ids, stage=int(mujoco.mjtStage.mjSTAGE_NONE))
        qpos = np.tile(self.init_qpos, (k, 1))
        qvel = np.zeros((k, self.model.nv))
        self.reset_pose(ids, qpos, qvel)
        self.qpos[ids] = qpos
        self.qvel[ids] = qvel
        self.ctrl[ids] = qpos[:, self.idx.act_qpos]
        if self.servo is not None:
            self.servo.reset(ids)
        self.browned_out[ids] = False
        self.batch.forward(ids)

        self.command[ids] = self.sample_command(k)
        for a in (self.last_act, self.last_last_act, self.last_last_last_act, self.head_offset,
                  self.feet_air_time, self.swing_peak):
            a[ids] = 0.0
        self.action_history[ids] = 0.0
        self.motor_targets[ids] = self.default_actuator
        self.policy_targets[ids] = self.default_actuator
        self.last_contact[ids] = False
        self.step_count[ids] = 0
        self.push_step[ids] = 0
        lo, hi = self.cfg.push.interval_range
        self.push_interval[ids] = np.maximum(1, np.round(self.rng.uniform(lo, hi, k) / self.dt))
        self.episode_step[ids] = 0
        self.episode_return[ids] = 0.0
        self.on_reset(ids)

        self._read_sensors()
        self.contact[ids] = self._contacts()[ids]
        obs = self.policy_obs(self._contacts())
        self.obs[ids] = obs[ids]

    def observe_all(self) -> tuple[np.ndarray, np.ndarray]:
        return self.obs.copy(), self.privileged_obs(self.obs)

    # ---------------------------------------------------------------- sensors
    def _read_sensors(self) -> None:
        sd, s = self.sensordata, self._s
        self.gyro = sd[:, s["gyro"]]
        self.accel = sd[:, s["accelerometer"]]
        self.up = sd[:, s["upvector"]]
        self.local_linvel = sd[:, s["local_linvel"]]
        self.global_angvel = sd[:, s["global_angvel"]]
        q = sd[:, s["orientation"]]  # imu frame quaternion (w, x, y, z)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        # gravity in the imu frame: R^T (0, 0, -1)
        self.gravity = -np.stack(
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1
        )
        self.feet_vel = np.stack(
            [sd[:, s["left_foot_global_linvel"]], sd[:, s["right_foot_global_linvel"]]], axis=1
        )
        self.feet_pos = np.stack([sd[:, s["left_foot_pos"]], sd[:, s["right_foot_pos"]]], axis=1)

    def touching(self, geom: str) -> np.ndarray:
        """(n,) True where geom (one of contact_geoms) touches the floor."""
        a = self.idx.sensor(geom + "_floor").start
        return (self.sensordata[:, a] > 0) & (self.sensordata[:, a + 1] < 0)

    def bind_xmat(self) -> None:
        """Make self.xmat (n, nbody, 3, 3) available, for tasks that need body axes."""
        self._xmat = self.batch.bind("xmat")

    @property
    def xmat(self) -> np.ndarray:
        return self._xmat.reshape(self.n, self.model.nbody, 3, 3)

    def _contacts(self) -> np.ndarray:
        sd = self.sensordata
        return np.stack([(sd[:, a] > 0) & (sd[:, a + 1] < 0) for a in self._contact_adr], axis=1)

    def joint_angles(self) -> np.ndarray:
        """Servo angles as the encoders see them: joint + backlash joint."""
        q = self.qpos[:, self.idx.act_qpos].copy()
        bl = self.idx.backlash_qpos
        has = self.idx.has_backlash
        q[:, has] += self.qpos[:, bl[has]]
        return q

    def servo_qpos(self) -> np.ndarray:
        return self.qpos[:, self.idx.act_qpos]

    def servo_qvel(self) -> np.ndarray:
        return self.qvel[:, self.idx.act_qvel]

    # ------------------------------------------------------------ observation
    def _noise(self, shape, scale) -> np.ndarray:
        return (2 * self.rng.random(shape) - 1) * self.cfg.noise.level * scale

    def policy_obs(self, contact: np.ndarray) -> np.ndarray:
        n, nz = self.n, self.cfg.noise
        q = self.joint_angles()
        qd = self.servo_qvel()
        return np.hstack(
            [
                self.gyro + self._noise((n, 3), nz.gyro),
                self.accel + self._noise((n, 3), nz.accelerometer),
                self.command,
                q + self._noise(q.shape, self.q_noise) - self.default_actuator,
                (qd + self._noise(qd.shape, nz.joint_vel)) * self.cfg.dof_vel_scale,
                self.last_act,
                self.last_last_act,
                self.last_last_last_act,
                self.motor_targets,
                contact,
                self.policy_obs_phase(),
            ]
        ).astype(np.float32)

    def privileged_obs(self, obs: np.ndarray) -> np.ndarray:
        """What the critic sees: the policy observation plus the true state."""
        n = self.n
        return np.hstack(
            [
                obs,
                self.gyro,
                self.accel,
                self.gravity,
                self.local_linvel,
                self.global_angvel,
                self.joint_angles() - self.default_actuator,
                self.servo_qvel(),
                self.qpos[:, self.idx.free_qpos + 2 : self.idx.free_qpos + 3],
                self.actuator_force,
                self.contact,
                self.feet_vel.reshape(n, 6),
                self.feet_air_time,
                *self.servo_priv(),
                *self.extra_priv(),
            ]
        ).astype(np.float32)

    # ------------------------------------------------------------------ step
    def servo_priv(self) -> list[np.ndarray]:
        """Supply voltage and battery current, for the critic (real servo model only)."""
        if self.servo is None:
            return []
        return [self.servo.volts[:, None] - 7.4, self.servo.battery_amps[:, None] * 0.2]

    def physics_step(self) -> None:
        """One control step of physics; the real servo model refreshes in between."""
        if self.servo is None:
            self.batch.step(nstep=self.n_substeps)
            return
        k = min(self.servo.updates_per_step, self.n_substeps)
        left = self.n_substeps
        for i in range(k):
            per = left // (k - i)
            left -= per
            self.batch.step(nstep=per)
            self.servo.update(per * self.cfg.sim_dt)

    def compute_targets(self, action: np.ndarray) -> np.ndarray:
        """Policy targets (servo-speed limited) plus the head commands, as on the Pi."""
        max_step = self.cfg.max_motor_velocity * self.dt
        targets = self.default_actuator + action * self.action_scale_vec()
        targets = np.clip(targets, self.policy_targets - max_step, self.policy_targets + max_step)
        self.policy_targets = targets
        if self.cfg.head_commands_move_head:
            self.head_offset = self.head_offset + np.clip(
                self.command[:, 3:] - self.head_offset, -max_step, max_step
            )
            targets = targets.copy()
            targets[:, HEAD] += self.head_offset
        return targets

    def action_scale_vec(self):
        return self.cfg.action_scale

    def _push(self) -> None:
        p = self.cfg.push
        if not p.enable:
            return
        hit = (self.push_step + 1) % self.push_interval == 0
        if not hit.any():
            return
        ids = np.where(hit)[0]
        k = len(ids)
        theta = self.rng.uniform(0, 2 * np.pi, k)
        mag = self.rng.uniform(*p.magnitude_range, k)
        v = self.idx.free_qvel
        self.qvel[ids, v] += np.cos(theta) * mag
        self.qvel[ids, v + 1] += np.sin(theta) * mag
        kick = np.asarray(p.kick_roll_pitch, float)
        if kick.any():
            self.qvel[ids, v + 3 : v + 5] += self.rng.uniform(-1, 1, (k, 2)) * kick

    def step(self, action: np.ndarray):
        """Advance every duck one control step.

        Returns (obs, priv, reward, done, truncated, info). Ducks whose episode
        ended are reset at once: their obs is the new episode's first one, as
        with Brax's auto-reset (PPO masks the step's bootstrap on truncation).
        """
        action = np.asarray(action, np.float64)
        self.before_step()
        # Action delay: 0 .. max_delay-1 control steps.
        self.action_history = np.roll(self.action_history, 1, axis=1)
        self.action_history[:, 0] = action
        d = self.rng.integers(0, self.action_history.shape[1], self.n)
        delayed = self.action_history[np.arange(self.n), d]

        self._push()
        targets = self.compute_targets(delayed)
        self.ctrl[:] = targets
        self.physics_step()
        self.motor_targets = targets
        self._read_sensors()

        contact = self._contacts()
        self.contact = contact
        contact_filt = contact | self.last_contact
        self.first_contact = (self.feet_air_time > 0.0) & contact_filt
        self.feet_air_time += self.dt
        self.swing_peak = np.maximum(self.swing_peak, self.feet_pos[:, :, 2])
        self.after_physics()

        seen = contact
        if self.cfg.noise.contact_flip > 0:
            seen = contact ^ (self.rng.random(contact.shape) < self.cfg.noise.contact_flip)
        obs = self.policy_obs(seen)
        nan = ~np.isfinite(self.qpos).all(1) | ~np.isfinite(self.qvel).all(1)
        terminated = self.termination() | nan
        if self.servo is not None:
            # supply too low for too long: on the real duck the Pi reboots
            self.browned_out = self.servo.brownout(self.dt)
            self.step_volts = self.servo.volts.copy()
            self.step_battery_amps = self.servo.battery_amps.copy()
            terminated = terminated | self.browned_out

        terms = self.rewards(action)
        scales = self.cfg.reward_scales
        if self.servo is not None and "battery_amps" in scales:
            terms["battery_amps"] = np.maximum(self.servo.battery_amps - self.cfg.servo.amps_free, 0.0)
        total = np.zeros(self.n)
        for k, v in terms.items():
            total += np.nan_to_num(v) * scales[k]
        reward = np.clip(total * self.dt, 0.0, 10000.0)

        # bookkeeping, as the Playground envs
        self.step_count += 1
        self.push_step += 1
        self.last_last_last_act = self.last_last_act
        self.last_last_act = self.last_act
        self.last_act = action.copy()
        resample = self.step_count > self.cfg.command_resample_steps
        if resample.any():
            ids = np.where(resample)[0]
            self.command[ids] = self.sample_command(len(ids))
            self.on_command(ids)
        self.step_count[terminated | resample] = 0
        self.feet_air_time *= ~contact
        self.last_contact = contact
        self.swing_peak *= ~contact

        self.episode_step += 1
        self.episode_return += reward
        truncated = (self.episode_step >= self.cfg.episode_length) & ~terminated
        done = terminated | truncated
        info = {"reward_terms": {k: float(np.mean(v)) for k, v in terms.items()}}
        if self.servo is not None:
            info["servo"] = {
                "volts": float(self.servo.volts.mean()),
                "battery_amps": float(self.servo.battery_amps.mean()),
                "brownout": float(self.browned_out.mean()),
            }
        if done.any():
            ids = np.where(done)[0]
            info["episode_return"] = self.episode_return[ids].copy()
            info["episode_length"] = self.episode_step[ids].copy()
            info["episode_fell"] = terminated[ids].copy()
        self.obs = obs
        priv = self.privileged_obs(obs)
        if done.any():
            self.reset(ids)
            priv[ids] = self.privileged_obs(self.obs)[ids]
        return self.obs.copy(), priv, reward.astype(np.float32), done, truncated, info

    def on_command(self, ids: np.ndarray) -> None:
        """Called when ducks ids get a new command mid-episode."""

    # ---------------------------------------------------------------- helpers
    def head_command(self, k: int) -> np.ndarray:
        c, f, r = self.cfg, self.cfg.head_range_factor, self.rng
        return np.stack(
            [r.uniform(c[name][0] * f, c[name][1] * f, k)
             for name in ("neck_pitch_range", "head_pitch_range", "head_yaw_range", "head_roll_range")],
            axis=1,
        )

    def trunk_height_above_feet(self) -> np.ndarray:
        return self.xpos[:, self.idx.torso_body, 2] - self.feet_pos[:, :, 2].mean(1)


def yaw_quat(yaw: np.ndarray) -> np.ndarray:
    return np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], axis=1)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=1,
    )
