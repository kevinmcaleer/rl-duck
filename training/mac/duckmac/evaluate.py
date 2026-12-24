"""Score ONNX policies in the batched sim: how many ducks fall, and the return.

    python -m duckmac.evaluate --env walk ~/duck-policies/walk_m6b.onnx checkpoints/walk_mac1/*.onnx
    python -m duckmac.evaluate --env posture posture_m2.onnx --seconds 20 --set push.enable=False

Runs the policy the way the duck does (tanh of the mean, no sampling) on
--ducks ducks with random commands, pushes and randomized physics, for
--seconds, and prints per file: the share of ducks that fell, the mean reward
per second, and the mean of each reward term.
"""

from __future__ import annotations

import argparse
import glob

import numpy as np

from . import envs


def evaluate(env, policy_path: str, seconds: float, seed: int) -> dict:
    import torch

    from .networks import ActorCritic
    from .onnx_io import import_onnx

    obs, priv = env.observe_all()
    net = ActorCritic(obs.shape[1], priv.shape[1], env.action_size)
    import_onnx(policy_path, net)  # checked against onnxruntime on load
    env.rng = np.random.default_rng(seed)
    env.reset(np.arange(env.n))
    obs, _ = env.observe_all()
    fell = np.zeros(env.n, bool)
    alive_reward = np.zeros(env.n)
    terms: dict[str, float] = {}
    steps = int(seconds / env.dt)
    for _ in range(steps):
        with torch.no_grad():
            act = net.deterministic(torch.from_numpy(obs)).numpy()
        obs, _, r, done, trunc, info = env.step(act)
        fell |= done & ~trunc
        alive_reward += np.where(fell, 0.0, r)
        for k, v in info["reward_terms"].items():
            terms[k] = terms.get(k, 0.0) + v / steps
    return {
        "fell": float(fell.mean()),
        "reward_per_s": float(alive_reward.mean() / seconds),
        "terms": terms,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="+", help="ONNX files (globs work)")
    p.add_argument("--env", default="walk", help=f"one of {', '.join(sorted(envs.ENVS))}")
    p.add_argument("--ducks", type=int, default=256)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--playground")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = p.parse_args(argv)
    cls = envs.make(a.env)
    cfg = cls.default_config().override(a.set)
    cfg.episode_length = 10**9  # one long episode; a fall ends it
    env = cls(a.ducks, cfg, playground=a.playground, seed=a.seed)
    files = [f for pat in a.policies for f in sorted(glob.glob(pat)) or [pat]]
    print(f"{a.env}: {a.ducks} ducks, {a.seconds:.0f} s each, random commands and pushes")
    for f in files:
        # ducks that fell stop being scored but keep stepping (they reset)
        res = evaluate(env, f, a.seconds, a.seed)
        top = ", ".join(f"{k} {v:.3g}" for k, v in res["terms"].items())
        print(f"{f}\n    fell {res['fell']:.0%}  reward/s {res['reward_per_s']:.2f}  [{top}]")


if __name__ == "__main__":
    main()
