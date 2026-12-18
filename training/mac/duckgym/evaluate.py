"""Score a policy (an ONNX file or a training checkpoint) on fixed joystick commands."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import EnvConfig, RunConfig
from .env import BatchDuckEnv

COMMANDS = {
    "stand": [0.0, 0.0, 0.0],
    "forward": [0.15, 0.0, 0.0],
    "backward": [-0.15, 0.0, 0.0],
    "left": [0.0, 0.2, 0.0],
    "right": [0.0, -0.2, 0.0],
    "turn_left": [0.0, 0.0, 1.0],
    "turn_right": [0.0, 0.0, -1.0],
}


class Policy:
    """Callable obs (N, 101) -> actions (N, 14) in [-1, 1]."""

    def __init__(self, path: Path):
        path = Path(path)
        self.path = path
        if path.suffix == ".onnx":
            import onnxruntime as ort

            self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.batch = self.sess.get_inputs()[0].shape[0]
            self.fn = self._onnx
        else:
            import torch

            from .ppo import Actor, RunningNorm

            s = torch.load(path, map_location="cpu", weights_only=False)
            cfg = RunConfig.from_dict(s["config"])
            self.actor = Actor(101, 14, cfg.ppo.hidden)
            self.actor.load_state_dict(s["actor"])
            norm = RunningNorm(101)
            norm.load(s["obs_norm"])
            self.m, self.s = norm.torch()
            self.fn = self._torch

    def _onnx(self, obs):
        if self.batch == 1:  # fixed-batch file, e.g. upstream's
            return np.concatenate([self.sess.run(None, {"obs": o[None]})[0] for o in obs])
        return self.sess.run(None, {"obs": obs})[0]

    def _torch(self, obs):
        import torch

        with torch.no_grad():
            loc, _ = self.actor((torch.from_numpy(obs) - self.m) / self.s)
            return torch.tanh(loc).numpy()

    def __call__(self, obs):
        return self.fn(obs)


def evaluate(policy_path: Path, env_cfg: EnvConfig | None = None, seconds: float = 20.0,
             repeats: int = 4, playground: str | None = None, noise: bool = False,
             randomize: bool = False, pushes: bool = False, seed: int = 123) -> dict:
    cfg = env_cfg or EnvConfig()
    cfg.noise_level = 1.0 if noise else 0.0
    if not noise:
        cfg.action_max_delay = 0
    cfg.randomize = randomize
    cfg.push_enable = pushes
    cfg.episode_length = 10**9
    names = list(COMMANDS)
    n = len(names) * repeats
    env = BatchDuckEnv(cfg, n, playground=playground, threads=0, seed=seed)
    policy = Policy(policy_path)
    obs, _ = env.reset()
    cmd = np.zeros((n, 7))
    cmd[:, :3] = np.repeat([COMMANDS[k] for k in names], repeats, axis=0)
    env.set_commands(cmd)
    env.info["step"][:] = -(10**9)  # never resample the command

    steps = int(seconds / env.dt)
    settle = int(2.0 / env.dt)  # ignore the first 2 s when measuring tracking
    fell = np.zeros(n, bool)
    vel = np.zeros((n, 3))
    count = 0
    ret = np.zeros(n)
    t0 = time.time()
    for k in range(steps):
        obs, _, r, done, _, _ = env.step(policy(obs))
        fell |= done
        ret += r
        if done.any():  # keep the fallen ones on the same command
            env.set_commands(cmd[done], np.where(done)[0])
            env.info["step"][done] = -(10**9)
        if k >= settle:
            sd = env.sensordata
            vel += np.c_[sd[:, env.s_linvel][:, :2], sd[:, env.s_gyro][:, 2]]
            count += 1
    vel /= max(count, 1)
    env.close()
    report = {"policy": str(policy_path), "seconds": seconds, "wall_s": round(time.time() - t0, 1),
              "commands": {}}
    for j, name in enumerate(names):
        sl = slice(j * repeats, (j + 1) * repeats)
        report["commands"][name] = {
            "command [vx, vy, yaw]": COMMANDS[name],
            "measured [vx, vy, yaw]": np.round(vel[sl].mean(0), 3).tolist(),
            "fell": int(fell[sl].sum()),
            "return_per_step": round(float(ret[sl].mean() / steps), 3),
        }
    report["total_falls"] = int(fell.sum())
    report["mean_return_per_step"] = round(float(ret.mean() / steps), 3)
    return report


def print_report(rep: dict):
    print(f"\n{rep['policy']}  ({rep['seconds']} s per command, {rep['wall_s']} s wall)")
    print(f"{'command':<11} {'asked vx vy yaw':<22} {'got vx vy yaw':<24} falls  reward/step")
    for name, r in rep["commands"].items():
        a = " ".join(f"{v:+.2f}" for v in r["command [vx, vy, yaw]"])
        g = " ".join(f"{v:+.3f}" for v in r["measured [vx, vy, yaw]"])
        print(f"{name:<11} {a:<22} {g:<24} {r['fell']:<6} {r['return_per_step']:.3f}")
    print(f"total falls {rep['total_falls']}, mean reward/step {rep['mean_return_per_step']}")
    print("Note: the y reward has a 0.1 m/s dead band, so sideways tracking is loose by design.")
