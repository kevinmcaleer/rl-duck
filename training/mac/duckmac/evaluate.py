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


def evaluate(env, policy_path: str, seconds: float, seed: int, command=None) -> dict:
    import torch

    from .networks import ActorCritic
    from .onnx_io import import_onnx

    obs, priv = env.observe_all()
    net = ActorCritic(obs.shape[1], priv.shape[1], env.action_size)
    import_onnx(policy_path, net)  # checked against onnxruntime on load
    env.rng = np.random.default_rng(seed)
    env.reset(np.arange(env.n))
    if command is not None:
        env.command[:] = command
        env.reset(np.arange(env.n))  # first observation with the fixed command
        env.command[:] = command
    obs, _ = env.observe_all()
    fell = np.zeros(env.n, bool)
    brownout = np.zeros(env.n, bool)
    amps, volts, peak_amps, low_volts = 0.0, 0.0, np.zeros(env.n), np.full(env.n, 99.0)
    alive_reward = np.zeros(env.n)
    terms: dict[str, float] = {}
    steps = int(seconds / env.dt)
    for _ in range(steps):
        with torch.no_grad():
            act = net.deterministic(torch.from_numpy(obs)).numpy()
        obs, _, r, done, trunc, info = env.step(act)
        if command is not None:  # hold the command (also after a fall resets a duck)
            env.command[:] = command
            obs[:, 6:13] = command
        if env.servo is not None:  # the step's values, read by the env before any reset
            brownout |= env.browned_out & ~fell
            alive = ~fell
            peak_amps = np.where(alive, np.maximum(peak_amps, env.step_battery_amps), peak_amps)
            low_volts = np.where(alive, np.minimum(low_volts, env.step_volts), low_volts)
            amps += env.step_battery_amps[alive].mean() / steps if alive.any() else 0.0
            volts += env.step_volts[alive].mean() / steps if alive.any() else 0.0
        fell |= done & ~trunc
        alive_reward += np.where(fell, 0.0, r)
        for k, v in info["reward_terms"].items():
            terms[k] = terms.get(k, 0.0) + v / steps
    servo = {}
    if env.servo is not None:
        servo = {
            "brownout": float(brownout.mean()),
            "amps": amps,
            "volts": volts,
            "peak_amps": float(np.percentile(peak_amps, 90)),
            "low_volts": float(np.percentile(low_volts, 10)),
        }
    return {
        "servo": servo,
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
    p.add_argument("--command", nargs=7, type=float, metavar="C",
                   help="hold one command, e.g. 0.1 0 0 0 0 0 0 (default: random, as in training)")
    p.add_argument("--runpod", action="store_true",
                   help="score as training/eval/walk_balance.py does on RunPod: command 0.1 0 0 0 0 0 0, "
                        "no physics randomization, 64 ducks")
    p.add_argument("--real-servos", action="store_true",
                   help="closer servo model: supply voltage, shared battery sag, load friction (servo.model=real)")
    p.add_argument("--playground")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = p.parse_args(argv)
    cls = envs.make(a.env)
    cfg = cls.default_config()
    if a.runpod:
        cfg.randomize.enable = False
        a.command = a.command or [0.1, 0, 0, 0, 0, 0, 0]
        a.ducks = 64
    if a.real_servos:
        cfg.servo.model = "real"
    cfg.override(a.set)
    cfg.episode_length = 10**9  # one long episode; a fall ends it
    env = cls(a.ducks, cfg, playground=a.playground, seed=a.seed)
    files = [f for pat in a.policies for f in sorted(glob.glob(pat)) or [pat]]
    what = f"command {a.command}" if a.command else "random commands"
    rand = "randomized physics" if cfg.randomize.enable else "no physics randomization"
    print(f"{a.env}: {a.ducks} ducks, {a.seconds:.0f} s each, {what}, pushes, {rand}")
    for f in files:
        # ducks that fell stop being scored but keep stepping (they reset)
        res = evaluate(env, f, a.seconds, a.seed, a.command)
        top = ", ".join(f"{k} {v:.3g}" for k, v in res["terms"].items())
        print(f"{f}\n    fell {res['fell']:.0%}  reward/s {res['reward_per_s']:.2f}  [{top}]")
        if res["servo"]:
            sv = res["servo"]
            print(f"    battery: {sv['amps']:.1f} A average, {sv['peak_amps']:.1f} A peak (1 duck in 10 goes higher), "
                  f"{sv['volts']:.1f} V average, lowest {sv['low_volts']:.1f} V (1 in 10 goes lower), "
                  f"{sv['brownout']:.0%} ended by brownout (counted in fell)")


if __name__ == "__main__":
    main()
