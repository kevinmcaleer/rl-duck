"""How fast does this Mac train? Times the physics, the whole env and the learner.

    python -m duckmac.bench            # about 2 minutes
    python -m duckmac.bench --quick    # about 30 s

Prints environment steps per second for a few physics thread counts (Apple
chips mix performance and efficiency cores, so all cores isn't always
fastest), the time for one PPO update on each learner device, and what a
300M-step walk run would take.
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np
import torch

from .envs import Walk
from .networks import ActorCritic
from .ppo import PPOConfig, Trainer


def physics_rate(n: int, threads: int, seconds: float, playground) -> tuple[float, float]:
    env = Walk(n, playground=playground, nthread=threads)
    rng = np.random.default_rng(0)
    act = rng.uniform(-0.3, 0.3, (n, 14))
    env.step(act)
    t0, k = time.perf_counter(), 0
    while time.perf_counter() - t0 < seconds:
        env.ctrl[:] = env.default_actuator + 0.25 * act
        env.batch.step(nstep=env.n_substeps)
        k += 1
    phys = n * k / (time.perf_counter() - t0)
    t0, k = time.perf_counter(), 0
    while time.perf_counter() - t0 < seconds:
        env.step(act)
        k += 1
    full = n * k / (time.perf_counter() - t0)
    return phys, full


def learner_time(device: str, playground) -> float:
    cfg = PPOConfig(num_envs=8192, num_timesteps=1)
    env = Walk(64, playground=playground)  # only for sizes
    obs, priv = env.observe_all()
    net = ActorCritic(obs.shape[1], priv.shape[1], 14)
    tr = Trainer.__new__(Trainer)
    tr.cfg, tr.device, tr.net = cfg, torch.device(device), net.to(device)
    tr.opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate)
    T, N = cfg.unroll_length, cfg.num_envs
    rng = np.random.default_rng(0)
    data = dict(
        obs=rng.standard_normal((T, N, obs.shape[1])).astype(np.float32),
        priv=rng.standard_normal((T + 1, N, priv.shape[1])).astype(np.float32),
        raw=rng.standard_normal((T, N, 14)).astype(np.float32),
        logp=rng.standard_normal((T, N)).astype(np.float32),
        rew=rng.random((T, N)).astype(np.float32),
        done=(rng.random((T, N)) < 0.01).astype(np.float32),
        trunc=np.zeros((T, N), np.float32),
    )
    tr.update(data)  # warm-up
    t0 = time.perf_counter()
    tr.update(data)
    return time.perf_counter() - t0


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--playground")
    a = p.parse_args(argv)
    secs = 3.0 if a.quick else 8.0
    cores = os.cpu_count() or 1
    print(f"{platform.platform()}, {platform.processor() or platform.machine()}, {cores} cores, "
          f"torch {torch.__version__}, MPS {'yes' if torch.backends.mps.is_available() else 'no'}")
    options = sorted({cores, max(1, cores - 2), max(1, cores // 2)}, reverse=True)
    if a.quick:
        options = options[:1]
    best = (0.0, 0)
    for th in options:
        phys, full = physics_rate(8192, th, secs, a.playground)
        print(f"  {th:2d} threads: physics {phys:9,.0f} steps/s, env with obs+rewards {full:9,.0f} steps/s")
        best = max(best, (full, th))
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    learn = {}
    for d in devices:
        learn[d] = learner_time(d, a.playground)
        print(f"  learner on {d}: {learn[d]:.2f} s per PPO update (163,840 steps)")
    full, th = best
    rollout = 163_840 / full * 1.05  # + policy inference
    upd = min(learn.values())
    per_iter = rollout + upd
    total = 300e6 / 163_840 * per_iter
    print(f"\nBest: {th} physics threads, learner on {min(learn, key=learn.get)}.")
    print(f"About {163_840 / per_iter:,.0f} steps/s overall: a 300M-step walk run would take "
          f"{total / 3600:.1f} h (RunPod 4090: ~0.7 h).")


if __name__ == "__main__":
    main()
