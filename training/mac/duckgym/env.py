"""Open Duck Mini v2 joystick environment on plain CPU MuJoCo, batched over threads.

A line-by-line port of Open_Duck_Playground's MJX/JAX joystick env
(playground/open_duck_mini_v2/joystick.py). Physics runs in MuJoCo's C engine:
each worker thread steps its slice of environments with mj_step(nstep=10), which
releases the GIL, so the threads use separate cores. Observations, rewards and
resets are computed for the whole batch at once in NumPy.

The policy observation (101 floats) and action (14 floats) match upstream and the
Pi runtime exactly. Upstream quirks are kept on purpose (see the README).
"""

from __future__ import annotations

import glob
import math
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from .config import EnvConfig

SCENES = {
    "flat_terrain": "scene_flat_terrain.xml",
    "flat_terrain_backlash": "scene_flat_terrain_backlash.xml",
    "rough_terrain_backlash": "scene_rough_terrain_backlash.xml",
}
FEET_SITES = ["left_foot", "right_foot"]
FEET_GEOMS = ["left_foot_bottom_tpu", "right_foot_bottom_tpu"]
TORSO_BODY = "trunk_assembly"
# Upstream's joint-noise array is filled using indices from the 10 leg joints but
# applied to all 14 actuators, so the noise lands on these actuator indices.
_HIP_IDX = [0, 1, 2, 5, 6, 7]
_KNEE_IDX = [3, 8]
_ANKLE_IDX = [4, 9]

OBS_SIZE = 101
PRIV_SIZE = 212
ACT_SIZE = 14


def find_playground(path: str | None = None) -> Path:
    """Locate an Open_Duck_Playground clone."""
    candidates = [path, os.environ.get("DUCK_PLAYGROUND")]
    here = Path(__file__).resolve()
    candidates += [str(p / "Open_Duck_Playground") for p in list(here.parents)[:6]]
    candidates += [str(Path.home() / "Open_Duck_Playground")]
    for c in candidates:
        if c and (Path(c) / "playground" / "open_duck_mini_v2" / "xmls").is_dir():
            return Path(c)
    raise SystemExit(
        "Can't find Open_Duck_Playground. Clone it next to rl-duck, or pass "
        "--playground /path/to/Open_Duck_Playground (or set DUCK_PLAYGROUND)."
    )


def load_model(playground: Path, task: str) -> mujoco.MjModel:
    xmls = playground / "playground" / "open_duck_mini_v2" / "xmls"
    files = glob.glob(str(xmls / "*.xml")) + glob.glob(str(xmls / "assets" / "*"))
    assets = {os.path.basename(p): Path(p).read_bytes() for p in files}
    scene = (xmls / SCENES[task]).read_text()
    model = mujoco.MjModel.from_xml_string(scene, assets=assets)
    model.opt.timestep = 0.002
    return model


class ReferenceMotion:
    """Polynomial reference gaits, precomputed into a lookup table.

    Same lookup as upstream's PolyReferenceMotion: the command picks the nearest gait
    on the (dx, dy, dtheta) grid, and the step counter picks the frame in the period.
    """

    def __init__(self, pkl_path: Path):
        data = pickle.load(open(pkl_path, "rb"))
        entries = {}
        for name, entry in data.items():
            dx, dy, dth = (float(s) for s in name.split("_")[:3])
            entries[(dx, dy, dth)] = entry
        first = next(iter(data.values()))
        self.nb_steps = int(first["period"] * first["fps"])
        self.dxs = np.array(sorted({k[0] for k in entries}))
        self.dys = np.array(sorted({k[1] for k in entries}))
        self.dths = np.array(sorted({k[2] for k in entries}))
        # Upstream range starts at [0, 0] and widens, so it always includes 0.
        self.ranges = [
            (min(0.0, a.min()), max(0.0, a.max())) for a in (self.dxs, self.dys, self.dths)
        ]
        t = np.clip((np.arange(self.nb_steps) % self.nb_steps) / self.nb_steps, 0.0, 1.0)
        dim = len(first["coefficients"])
        table = np.zeros((len(self.dxs), len(self.dys), len(self.dths), self.nb_steps, dim))
        for (dx, dy, dth), entry in entries.items():
            ix = int(np.where(self.dxs == dx)[0][0])
            iy = int(np.where(self.dys == dy)[0][0])
            ith = int(np.where(self.dths == dth)[0][0])
            for j, coeffs in enumerate(entry["coefficients"].values()):
                table[ix, iy, ith, :, j] = np.polyval(np.flip(np.asarray(coeffs)), t)
        self.table = table.astype(np.float64)
        self.dim = dim

    def index(self, cmd: np.ndarray) -> np.ndarray:
        """(N, 7) commands -> (N, 3) grid indices."""
        out = np.empty((len(cmd), 3), dtype=np.int64)
        for k, grid in enumerate((self.dxs, self.dys, self.dths)):
            v = np.clip(cmd[:, k], *self.ranges[k])
            out[:, k] = np.argmin(np.abs(grid[None, :] - v[:, None]), axis=1)
        return out

    def frames(self, idx: np.ndarray, i: np.ndarray) -> np.ndarray:
        return self.table[idx[:, 0], idx[:, 1], idx[:, 2], i % self.nb_steps]


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


class BatchDuckEnv:
    def __init__(
        self,
        cfg: EnvConfig,
        num_envs: int,
        playground: Path | None = None,
        threads: int = 0,
        seed: int = 0,
    ):
        self.cfg = cfg
        self.n = num_envs
        self.rng = np.random.default_rng(seed)
        self.playground = find_playground(str(playground) if playground else None)
        base = load_model(self.playground, cfg.task)
        torso = base.body(TORSO_BODY).id
        if cfg.trunk_mass is not None:
            base.body_mass[torso] = cfg.trunk_mass
            mujoco.mj_setConst(base, mujoco.MjData(base))
        self.base_model = base
        self.n_substeps = int(round(cfg.ctrl_dt / cfg.sim_dt))
        self.dt = cfg.ctrl_dt

        m = base
        self.act_names = [m.actuator(k).name for k in range(m.nu)]
        joint_names = [m.jnt(k).name for k in range(m.njnt)]
        self.qadr = np.array([m.joint(n).qposadr[0] for n in self.act_names])
        self.vadr = np.array([m.joint(n).dofadr[0] for n in self.act_names])
        self.backlash_qadr = np.array(
            [m.joint(n + "_backlash").qposadr[0] if n + "_backlash" in joint_names else -1
             for n in self.act_names]
        )
        free = [k for k in range(m.njnt) if m.jnt_type[k] == mujoco.mjtJoint.mjJNT_FREE][0]
        self.fb_q = int(m.jnt_qposadr[free])
        self.fb_v = int(m.jnt_dofadr[free])

        def sens(name):
            s = m.sensor(name)
            return slice(int(s.adr[0]), int(s.adr[0] + s.dim[0]))

        self.s_gyro = sens("gyro")
        self.s_acc = sens("accelerometer")
        self.s_linvel = sens("local_linvel")
        self.s_angvel = sens("global_angvel")
        self.s_up = sens("upvector")
        self.s_feetvel = [sens(f"{s}_global_linvel") for s in FEET_SITES]
        self.imu_site = m.site("imu").id
        self.floor_geom = m.geom("floor").id
        self.feet_geoms = np.array([m.geom(g).id for g in FEET_GEOMS])

        home = m.keyframe("home")
        self.init_q = home.qpos.copy()
        self.default = home.ctrl.copy()

        noise = np.zeros(m.nu)
        noise[_HIP_IDX] = cfg.hip_pos_noise
        noise[_KNEE_IDX] = cfg.knee_pos_noise
        noise[_ANKLE_IDX] = cfg.ankle_pos_noise
        self.qpos_noise = noise

        self.ref = None
        if cfg.use_imitation_reward:
            pkl = self.playground / "playground" / "open_duck_mini_v2" / "data" / "polynomial_coefficients.pkl"
            self.ref = ReferenceMotion(pkl)
        self.period = self.ref.nb_steps if self.ref else 1
        self.ref_dim = self.ref.dim if self.ref else 0

        # Domain randomization: a pool of randomized copies of the model.
        self.models = [base]
        if cfg.randomize:
            self.models = [self._randomized_model() for _ in range(max(1, cfg.model_pool_size))]
        self.model_idx = np.zeros(self.n, dtype=np.int64)
        self.datas = [mujoco.MjData(base) for _ in range(self.n)]

        self.threads = threads or _performance_cores()
        self.pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None
        bounds = np.linspace(0, self.n, self.threads + 1).astype(int)
        self.slices = [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]

        nu, nq, nv, ns = m.nu, m.nq, m.nv, m.nsensordata
        self.qpos = np.zeros((self.n, nq))
        self.qvel = np.zeros((self.n, nv))
        self.sensordata = np.zeros((self.n, ns))
        self.act_force = np.zeros((self.n, nu))
        self.imu_xmat = np.zeros((self.n, 9))
        self.contact = np.zeros((self.n, 2), dtype=bool)
        self.ctrl = np.zeros((self.n, nu))
        self.push_vel = np.zeros((self.n, 2))
        self.nan = np.zeros(self.n, dtype=bool)

        md = cfg.action_max_delay
        self.info = {
            "step": np.zeros(self.n, dtype=np.int64),
            "episode_t": np.zeros(self.n, dtype=np.int64),
            "command": np.zeros((self.n, 7)),
            "ref_idx": np.zeros((self.n, 3), dtype=np.int64),
            "last_act": np.zeros((self.n, nu)),
            "last_last_act": np.zeros((self.n, nu)),
            "last_last_last_act": np.zeros((self.n, nu)),
            "motor_targets": np.zeros((self.n, nu)),
            "policy_targets": np.zeros((self.n, nu)),
            "head_offset": np.zeros((self.n, 4)),
            "feet_air_time": np.zeros((self.n, 2)),
            "last_contact": np.zeros((self.n, 2), dtype=bool),
            "push_step": np.zeros(self.n, dtype=np.int64),
            "push_interval": np.ones(self.n, dtype=np.int64),
            "action_history": np.zeros((self.n, max(md, 1), nu)),
            "imitation_i": np.zeros(self.n, dtype=np.int64),
            "phase": np.zeros((self.n, 2)),
            "ref": np.zeros((self.n, self.ref_dim)),
        }

    # ------------------------------------------------------------------ physics
    def _randomized_model(self) -> mujoco.MjModel:
        cfg, r = self.cfg, self.rng
        m = _copy_model(self.base_model)
        m.geom_friction[self.floor_geom, 0] = r.uniform(*cfg.floor_friction_range)
        dofs = np.where(self.base_model.dof_frictionloss > 0)[0]
        m.dof_frictionloss[dofs] *= r.uniform(*cfg.frictionloss_range, size=len(dofs))
        m.dof_armature[dofs] *= r.uniform(*cfg.armature_range, size=len(dofs))
        torso = m.body(TORSO_BODY).id
        m.body_ipos[torso] += r.uniform(-1, 1, size=3) * np.asarray(cfg.com_offset)
        m.body_mass[:] *= r.uniform(*cfg.link_mass_range, size=m.nbody)
        m.body_mass[torso] = max(0.05, m.body_mass[torso] + r.uniform(-1, 1) * cfg.torso_mass_offset)
        jnt = m.dof_jntid[dofs]
        m.qpos0[m.jnt_qposadr[jnt]] += r.uniform(-1, 1, size=len(dofs)) * cfg.qpos0_offset
        kp = m.actuator_gainprm[:, 0] * r.uniform(*cfg.kp_range, size=m.nu)
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        mujoco.mj_setConst(m, mujoco.MjData(m))
        return m

    def _step_slice(self, sl):
        a, b = sl
        models, datas, idx = self.models, self.datas, self.model_idx
        ctrl, push = self.ctrl, self.push_vel
        nstep = self.n_substeps
        fb = self.fb_v
        for i in range(a, b):
            d = datas[i]
            if push[i, 0] != 0.0 or push[i, 1] != 0.0:
                d.qvel[fb : fb + 2] += push[i]
            d.ctrl[:] = ctrl[i]
            mujoco.mj_step(models[idx[i]], d, nstep=nstep)
            self._gather(i, d)

    def _gather(self, i, d):
        self.qpos[i] = d.qpos
        self.qvel[i] = d.qvel
        self.sensordata[i] = d.sensordata
        self.act_force[i] = d.actuator_force
        self.imu_xmat[i] = d.site_xmat[self.imu_site]
        c = (False, False)
        if d.ncon:
            geom = d.contact.geom
            dist = d.contact.dist
            touching = dist < 0
            c = tuple(
                bool(np.any(touching & (((geom[:, 0] == f) & (geom[:, 1] == self.floor_geom))
                                         | ((geom[:, 1] == f) & (geom[:, 0] == self.floor_geom)))))
                for f in self.feet_geoms
            )
        self.contact[i] = c
        self.nan[i] = not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())

    def _physics(self):
        if self.pool is None:
            for sl in self.slices:
                self._step_slice(sl)
        else:
            list(self.pool.map(self._step_slice, self.slices))

    # ------------------------------------------------------------------ commands
    def _sample_commands(self, k: int) -> np.ndarray:
        c, r = self.cfg, self.rng
        f = c.head_range_factor
        cmd = np.stack(
            [
                r.uniform(*c.lin_vel_x, size=k),
                r.uniform(*c.lin_vel_y, size=k),
                r.uniform(*c.ang_vel_yaw, size=k),
                r.uniform(c.neck_pitch_range[0] * f, c.neck_pitch_range[1] * f, size=k),
                r.uniform(c.head_pitch_range[0] * f, c.head_pitch_range[1] * f, size=k),
                r.uniform(c.head_yaw_range[0] * f, c.head_yaw_range[1] * f, size=k),
                r.uniform(c.head_roll_range[0] * f, c.head_roll_range[1] * f, size=k),
            ],
            axis=1,
        )
        cmd[r.random(k) < c.zero_command_prob] = 0.0
        return cmd

    def set_commands(self, cmd: np.ndarray, ids: np.ndarray | None = None):
        ids = np.arange(self.n) if ids is None else ids
        self.info["command"][ids] = cmd
        if self.ref is not None:
            self.info["ref_idx"][ids] = self.ref.index(self.info["command"][ids])

    # ------------------------------------------------------------------ reset
    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._reset_ids(np.arange(self.n))
        return self._obs(self.info, self.contact)

    def _reset_ids(self, ids: np.ndarray):
        if len(ids) == 0:
            return
        r, k, info = self.rng, len(ids), self.info
        qpos = np.repeat(self.init_q[None], k, axis=0)
        qpos[:, self.fb_q : self.fb_q + 2] += r.uniform(-0.05, 0.05, size=(k, 2))
        yaw = r.uniform(-3.14, 3.14, size=k)
        yq = np.stack([np.cos(yaw / 2), np.zeros(k), np.zeros(k), np.sin(yaw / 2)], axis=1)
        qpos[:, self.fb_q + 3 : self.fb_q + 7] = _quat_mul(qpos[:, self.fb_q + 3 : self.fb_q + 7], yq)
        qpos[:, self.qadr] *= r.uniform(0.5, 1.5, size=(k, len(self.qadr)))
        qvel = np.zeros((k, self.base_model.nv))
        qvel[:, self.fb_v : self.fb_v + 6] = r.uniform(-0.05, 0.05, size=(k, 6))
        ctrl = qpos[:, self.qadr]
        if self.cfg.randomize:
            self.model_idx[ids] = r.integers(0, len(self.models), size=k)
        for j, i in enumerate(ids):
            m, d = self.models[self.model_idx[i]], self.datas[i]
            mujoco.mj_resetData(m, d)
            d.qpos[:] = qpos[j]
            d.qvel[:] = qvel[j]
            d.ctrl[:] = ctrl[j]
            mujoco.mj_forward(m, d)
            self._gather(i, d)

        self.set_commands(self._sample_commands(k), ids)
        interval = r.uniform(*self.cfg.push_interval_range, size=k)
        info["push_interval"][ids] = np.maximum(1, np.round(interval / self.dt).astype(np.int64))
        info["push_step"][ids] = 0
        info["step"][ids] = 0
        info["episode_t"][ids] = 0
        for key in ("last_act", "last_last_act", "last_last_last_act", "action_history",
                    "feet_air_time", "head_offset", "phase"):
            info[key][ids] = 0.0
        info["last_contact"][ids] = False
        info["motor_targets"][ids] = self.default
        info["policy_targets"][ids] = self.default
        info["imitation_i"][ids] = 0
        if self.ref is not None:
            info["ref"][ids] = self.ref.frames(info["ref_idx"][ids], info["imitation_i"][ids])

    # ------------------------------------------------------------------ step
    def step(self, action: np.ndarray):
        """action: (N, 14) in [-1, 1]. Returns obs, privileged_obs, reward, done, truncated, metrics."""
        cfg, info, r, n = self.cfg, self.info, self.rng, self.n
        action = np.asarray(action, dtype=np.float64)

        if self.ref is not None:
            info["imitation_i"] = (info["imitation_i"] + 1) % self.period
            ang = info["imitation_i"] / self.period * 2 * np.pi
            info["phase"] = np.stack([np.cos(ang), np.sin(ang)], axis=1)
            info["ref"] = self.ref.frames(info["ref_idx"], info["imitation_i"])

        # Action delay (randint excludes the max, as upstream).
        if cfg.action_max_delay > 0:
            hist = np.roll(info["action_history"], 1, axis=1)
            hist[:, 0] = action
            info["action_history"] = hist
            delay = r.integers(cfg.action_min_delay, cfg.action_max_delay, size=n)
            act_delayed = hist[np.arange(n), delay]
        else:
            act_delayed = action

        # Pushes.
        if cfg.push_enable:
            due = (info["push_step"] + 1) % info["push_interval"] == 0
            theta = r.uniform(0, 2 * np.pi, size=n)
            mag = r.uniform(*cfg.push_magnitude_range, size=n)
            self.push_vel = np.stack([np.cos(theta), np.sin(theta)], axis=1) * (mag * due)[:, None]
        else:
            self.push_vel = np.zeros((n, 2))

        targets = self.default + act_delayed * cfg.action_scale
        max_step = cfg.max_motor_velocity * self.dt
        if cfg.use_motor_speed_limits:
            prev = info["policy_targets"] if cfg.apply_head_commands else info["motor_targets"]
            targets = np.clip(targets, prev - max_step, prev + max_step)
        if cfg.apply_head_commands:
            info["policy_targets"] = targets.copy()
            off = info["head_offset"]
            off = off + np.clip(info["command"][:, 3:] - off, -max_step, max_step)
            info["head_offset"] = off
            targets[:, 5:9] += off
        self.ctrl[:] = targets
        self._physics()
        info["motor_targets"] = targets

        contact = self.contact.copy()
        info["feet_air_time"] = info["feet_air_time"] + self.dt

        prev_act = info["last_act"]
        if cfg.match_runtime_action_history:
            self._shift_actions(action)
        obs, priv = self._obs(info, contact)
        up_z = self.sensordata[:, self.s_up][:, 2]
        done = (up_z < 0.0) | self.nan

        rewards = self._rewards(action, prev_act, contact)
        reward = sum(rewards.values()) * self.dt
        reward = np.clip(np.nan_to_num(reward), 0.0, 10000.0)

        info["step"] += 1
        info["push_step"] += 1
        if not cfg.match_runtime_action_history:
            self._shift_actions(action)
        resample = np.where(info["step"] > cfg.command_resample_steps)[0]
        if len(resample):
            self.set_commands(self._sample_commands(len(resample)), resample)
        info["step"][done | (info["step"] > cfg.command_resample_steps)] = 0
        info["feet_air_time"] = info["feet_air_time"] * ~contact
        info["last_contact"] = contact

        info["episode_t"] += 1
        truncated = (info["episode_t"] >= cfg.episode_length) & ~done
        finished = np.where(done | truncated)[0]
        if len(finished):
            self._reset_ids(finished)
            o2, p2 = self._obs(info, self.contact, ids=finished)
            obs[finished], priv[finished] = o2, p2

        return obs, priv, reward, done, truncated, rewards

    def _shift_actions(self, action):
        info = self.info
        info["last_last_last_act"] = info["last_last_act"]
        info["last_last_act"] = info["last_act"]
        info["last_act"] = action.copy()

    # ------------------------------------------------------------------ obs
    def _obs(self, info, contact, ids=None):
        cfg, r = self.cfg, self.rng
        sel = slice(None) if ids is None else ids
        sd = self.sensordata[sel]
        k = len(sd)
        lvl = cfg.noise_level
        qpos, qvel = self.qpos[sel], self.qvel[sel]

        gyro = sd[:, self.s_gyro]
        acc = sd[:, self.s_acc].copy()
        acc[:, 0] += cfg.accelerometer_x_bias
        noisy_gyro = gyro + (2 * r.random((k, 3)) - 1) * lvl * cfg.gyro_noise
        noisy_acc = acc + (2 * r.random((k, 3)) - 1) * lvl * cfg.accelerometer_noise

        joint = qpos[:, self.qadr].copy()
        has_bl = self.backlash_qadr >= 0
        joint[:, has_bl] += qpos[:, self.backlash_qadr[has_bl]]
        noisy_joint = joint + (2 * r.random(joint.shape) - 1) * lvl * self.qpos_noise
        jvel = qvel[:, self.vadr]
        noisy_jvel = jvel + (2 * r.random(jvel.shape) - 1) * lvl * cfg.joint_vel_noise

        def g(key):
            v = info[key]
            return v[sel]

        state = np.concatenate(
            [
                noisy_gyro,
                noisy_acc,
                g("command"),
                noisy_joint - self.default,
                noisy_jvel * cfg.dof_vel_scale,
                g("last_act"),
                g("last_last_act"),
                g("last_last_last_act"),
                g("motor_targets"),
                contact[sel].astype(np.float64),
                g("phase"),
            ],
            axis=1,
        )
        gravity = -self.imu_xmat[sel][:, 6:9]
        priv = np.concatenate(
            [
                state,
                gyro,
                sd[:, self.s_acc],
                gravity,
                sd[:, self.s_linvel],
                sd[:, self.s_angvel],
                joint - self.default,
                jvel,
                qpos[:, self.fb_q + 2 : self.fb_q + 3],
                self.act_force[sel],
                contact[sel].astype(np.float64),
                sd[:, self.s_feetvel[0]],
                sd[:, self.s_feetvel[1]],
                g("feet_air_time"),
                g("ref") if self.ref is not None else np.zeros((k, 0)),
                g("imitation_i")[:, None].astype(np.float64),
                g("phase"),
            ],
            axis=1,
        )
        state = np.nan_to_num(state).astype(np.float32)
        priv = np.nan_to_num(priv).astype(np.float32)
        return state, priv

    # ------------------------------------------------------------------ rewards
    def _rewards(self, action, last_act, contact) -> dict[str, np.ndarray]:
        cfg, info = self.cfg, self.info
        cmd = info["command"]
        sd = self.sensordata
        local_vel = sd[:, self.s_linvel]
        gyro = sd[:, self.s_gyro]
        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]
        cmd_norm = np.linalg.norm(cmd[:, :3], axis=1)

        err_x = np.square(cmd[:, 0] - local_vel[:, 0])
        err_y = np.clip(np.abs(local_vel[:, 1] - cmd[:, 1]) - 0.1, 0.0, None)
        lin = np.exp(-(err_x + np.square(err_y)) / cfg.tracking_sigma)
        ang = np.exp(-np.square(cmd[:, 2] - gyro[:, 2]) / cfg.tracking_sigma)
        torques = np.sum(np.square(self.act_force), axis=1)
        action_rate = np.sum(np.square(action - last_act), axis=1)
        alive = np.ones(self.n)
        stand = (np.sum(np.abs(jq - self.default), axis=1) + np.sum(np.abs(jv), axis=1)) * (cmd_norm < 0.01)

        out = {
            "tracking_lin_vel": lin * cfg.tracking_lin_vel,
            "tracking_ang_vel": ang * cfg.tracking_ang_vel,
            "torques": torques * cfg.torques,
            "action_rate": action_rate * cfg.action_rate,
            "alive": alive * cfg.alive,
            "stand_still": stand * cfg.stand_still,
        }
        if self.ref is not None:
            out["imitation"] = self._imitation(jq, jv, contact, cmd_norm) * cfg.imitation
        return {k: np.nan_to_num(v) for k, v in out.items()}

    def _imitation(self, jq, jv, contact, cmd_norm):
        ref = self.info["ref"]
        base_qvel = self.qvel[:, self.fb_v : self.fb_v + 6]
        lin, angv = base_qvel[:, :3], base_qvel[:, 3:6]
        legs = np.r_[0:5, 9:14]
        ref_legs = np.r_[0:5, 11:16]
        ref_jpos = ref[:, 0:16][:, ref_legs]
        ref_jvel = ref[:, 16:32][:, ref_legs]
        ref_contact = ref[:, 32:34] > 0.5
        ref_lin, ref_ang = ref[:, 34:37], ref[:, 37:40]
        rew = (
            np.exp(-8.0 * np.sum(np.square(lin[:, :2] - ref_lin[:, :2]), axis=1))
            + np.exp(-8.0 * np.square(lin[:, 2] - ref_lin[:, 2]))
            + 0.5 * np.exp(-2.0 * np.sum(np.square(angv[:, :2] - ref_ang[:, :2]), axis=1))
            + 0.5 * np.exp(-2.0 * np.square(angv[:, 2] - ref_ang[:, 2]))
            - 15.0 * np.sum(np.square(jq[:, legs] - ref_jpos), axis=1)
            - 1.0e-3 * np.sum(np.square(jv[:, legs] - ref_jvel), axis=1)
            + np.sum(contact == ref_contact, axis=1)
        )
        return rew * (cmd_norm > 0.01)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


def _copy_model(m: mujoco.MjModel) -> mujoco.MjModel:
    import copy

    return copy.deepcopy(m)


def _performance_cores() -> int:
    """Performance cores on Apple Silicon; otherwise all cores minus one."""
    try:
        import subprocess

        out = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True, timeout=2
        )
        if out.returncode == 0 and out.stdout.strip().isdigit():
            return max(1, int(out.stdout.strip()))
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2) - 1)
