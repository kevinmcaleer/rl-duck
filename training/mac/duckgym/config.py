"""Training settings.

Defaults copy Open_Duck_Playground's joystick env (playground/open_duck_mini_v2/joystick.py)
and the Brax PPO settings it borrows from BerkeleyHumanoidJoystickFlatTerrain, so a
policy trained here sees exactly what an upstream policy sees.

The "m1" preset adds Kev's duck-specific changes (see training/duck_changes/apply.py):
head commands applied in training, trunk mass from the weighed robot, wider randomization.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EnvConfig:
    task: str = "flat_terrain_backlash"
    ctrl_dt: float = 0.02
    sim_dt: float = 0.002
    episode_length: int = 1000
    action_scale: float = 0.25
    dof_vel_scale: float = 0.05
    max_motor_velocity: float = 5.24  # rad/s
    use_motor_speed_limits: bool = True
    use_imitation_reward: bool = True

    # Noise. Upstream draws delays with randint(min, max), which excludes max: 0-2 steps.
    noise_level: float = 1.0
    action_min_delay: int = 0
    action_max_delay: int = 3
    hip_pos_noise: float = 0.03
    knee_pos_noise: float = 0.05
    ankle_pos_noise: float = 0.08
    joint_vel_noise: float = 2.5
    gyro_noise: float = 0.1
    accelerometer_noise: float = 0.05
    # Upstream's training env tries to add 1.3 to accelerometer x but discards the
    # result, so no bias reaches the policy. mujoco_infer.py does add it. Keep 0.0 to
    # match training.
    accelerometer_x_bias: float = 0.0

    # Rewards (scale per term, then sum * ctrl_dt clipped to [0, 10000]).
    tracking_lin_vel: float = 2.5
    tracking_ang_vel: float = 6.0
    torques: float = -1.0e-3
    action_rate: float = -0.5
    stand_still: float = -0.2
    alive: float = 20.0
    imitation: float = 1.0
    tracking_sigma: float = 0.01

    # Pushes.
    push_enable: bool = True
    push_interval_range: tuple = (5.0, 10.0)
    push_magnitude_range: tuple = (0.1, 1.0)

    # Commands.
    lin_vel_x: tuple = (-0.15, 0.15)
    lin_vel_y: tuple = (-0.2, 0.2)
    ang_vel_yaw: tuple = (-1.0, 1.0)
    neck_pitch_range: tuple = (-0.34, 1.1)
    head_pitch_range: tuple = (-0.78, 0.78)
    head_yaw_range: tuple = (-1.5, 1.5)
    head_roll_range: tuple = (-0.5, 0.5)
    head_range_factor: float = 1.0
    zero_command_prob: float = 0.1
    command_resample_steps: int = 500

    # Kev's M1 changes.
    apply_head_commands: bool = False  # head commands move the head, as on the Pi
    trunk_mass: float | None = None  # kg; None keeps the XML value
    # Upstream's observation holds the actions from 2, 3 and 4 steps back (the history
    # shifts after the observation is built); the Pi runtime gives 1, 2 and 3. True
    # trains with the runtime's version. Off by default to match upstream.
    match_runtime_action_history: bool = False

    # Domain randomization (a pool of randomized models, re-drawn at each reset).
    randomize: bool = True
    model_pool_size: int = 64
    floor_friction_range: tuple = (0.5, 1.0)
    frictionloss_range: tuple = (0.9, 1.1)
    armature_range: tuple = (1.0, 1.05)
    com_offset: tuple = (0.05, 0.05, 0.05)  # +/- metres, x y z
    link_mass_range: tuple = (0.9, 1.1)
    torso_mass_offset: float = 0.1  # +/- kg
    qpos0_offset: float = 0.03
    kp_range: tuple = (0.9, 1.1)


@dataclass
class PPOConfig:
    num_envs: int = 1024
    unroll_length: int = 20
    num_minibatches: int = 8
    update_epochs: int = 4
    gamma: float = 0.97
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    entropy_cost: float = 0.005
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    normalize_advantage: bool = True
    hidden: tuple = (512, 256, 128)
    value_hidden: tuple = (512, 256, 128)
    total_steps: int = 150_000_000
    device: str = "cpu"


@dataclass
class RunConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    threads: int = 0  # 0 = one per CPU core the OS reports as performance cores
    seed: int = 0
    checkpoint_minutes: float = 10.0
    keep_checkpoints: int = 5
    eval_every: int = 50  # PPO iterations

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)

    @staticmethod
    def from_dict(d: dict) -> "RunConfig":
        env = EnvConfig(**{k: _tuple(v) for k, v in d.get("env", {}).items()})
        ppo = PPOConfig(**{k: _tuple(v) for k, v in d.get("ppo", {}).items()})
        rest = {k: v for k, v in d.items() if k not in ("env", "ppo")}
        return RunConfig(env=env, ppo=ppo, **rest)

    @staticmethod
    def load(path: Path) -> "RunConfig":
        return RunConfig.from_dict(json.loads(Path(path).read_text()))


def _tuple(v):
    return tuple(v) if isinstance(v, list) else v


REAL_MASS_KG = 2.1846
MJCF_MASS_KG = 2.1071
TRUNK_MASS_XML = 0.698526


def preset(name: str) -> RunConfig:
    cfg = RunConfig()
    if name in ("upstream", "default"):
        return cfg
    if name == "m1":
        cfg.env.apply_head_commands = True
        cfg.env.trunk_mass = round(TRUNK_MASS_XML + (REAL_MASS_KG - MJCF_MASS_KG), 6)
        cfg.env.com_offset = (0.08, 0.05, 0.05)
        cfg.env.kp_range = (0.8, 1.2)
        return cfg
    if name == "standing":
        # A cheap end-to-end check: zero commands, no imitation, no pushes.
        cfg.env.lin_vel_x = (0.0, 0.0)
        cfg.env.lin_vel_y = (0.0, 0.0)
        cfg.env.ang_vel_yaw = (0.0, 0.0)
        cfg.env.use_imitation_reward = False
        cfg.env.push_enable = False
        cfg.ppo.total_steps = 20_000_000
        return cfg
    raise SystemExit(f"Unknown preset {name!r}: use upstream, m1 or standing")
