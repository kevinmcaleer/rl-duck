"""How well, and how gently, get-up policies stand the duck up.

    python -m duckmac.getup_eval ~/duck-policies/getup_m4b.onnx --rollover ~/duck-policies/rollover_m5.onnx
    python -m duckmac.getup_eval checkpoints/getup_gentle1/*.onnx

Every duck starts from the gentle get-up's start bank (sitting, face down, on
its back, on a side, crouched; the same seed for every policy) and gets
--seconds to stand. With --rollover, ducks on their back use that policy
until they are off it, as the skills app does with --rollover.

Per start kind it prints:
    up       share standing (upright, tall, both feet down for 1 s) by the end
    time     median seconds to stand, of those that did
    head     mean seconds with the head or neck touching the floor
    peak     mean of each duck's highest servo torque (Nm; stall is ~3.35)
    sum|tau| mean of the 14 servos' |torque| added up: a stand-in for battery current
    limits   mean seconds with any joint within limit_margin of its end stop
    speed    mean of each duck's fastest joint speed (rad/s)
"""

from __future__ import annotations

import argparse
import glob

import numpy as np

from . import envs
from .envs.recover import START_KINDS

ON_BACK, ROLLED, ROLLED_SECONDS, BACK_SECONDS = 0.7, 0.3, 0.5, 1.0  # as skills.py


def load(path, env):
    from .networks import ActorCritic
    from .onnx_io import import_onnx

    obs, priv = env.observe_all()
    net = ActorCritic(obs.shape[1], priv.shape[1], env.action_size)
    import_onnx(path, net)
    return net


def run(env, getup_path, rollover_path, seconds, seed):
    import torch

    up_net = load(getup_path, env)
    roll_net = load(rollover_path, env) if rollover_path else None
    env.rng = np.random.default_rng(seed)
    env.reset(np.arange(env.n))
    kind = env.start_kind.copy()
    obs, _ = env.observe_all()
    n, dt = env.n, env.dt
    rolling = np.zeros(n, bool)
    back_for = np.zeros(n)
    rolled_for = np.zeros(n)
    stood_for = np.zeros(n)
    stood_at = np.full(n, np.nan)
    head = np.zeros(n)
    limits = np.zeros(n)
    peak = np.zeros(n)
    speed = np.zeros(n)
    current = np.zeros(n)
    margin = env.cfg.limit_margin
    steps = int(seconds / dt)
    for i in range(steps):
        with torch.no_grad():
            o = torch.from_numpy(obs)
            act = up_net.deterministic(o).numpy()
            if roll_net is not None and rolling.any():
                act[rolling] = roll_net.deterministic(o[rolling]).numpy()
        obs, _, _, _, _, _ = env.step(act)
        fwd_z = env.trunk_x()[:, 2]
        if roll_net is not None:
            back_for = np.where(fwd_z > ON_BACK, back_for + dt, 0.0)
            rolled_for = np.where(fwd_z < ROLLED, rolled_for + dt, 0.0)
            rolling |= (back_for >= BACK_SECONDS) | ((i == 0) & (fwd_z > ON_BACK))
            rolling &= ~(rolled_for >= ROLLED_SECONDS)
        q = env.servo_qpos()
        tau = np.abs(env.actuator_force)
        h = np.clip(env.xpos[:, env.idx.torso_body, 2] / env.home_z, 0.0, 1.0)
        standing = (env.upright_factor() > 0.8) & (h > 0.92) & env.contact.all(1)
        stood_for = np.where(standing, stood_for + dt, 0.0)
        new = np.isnan(stood_at) & (stood_for >= 1.0)
        stood_at[new] = (i + 1) * dt - 1.0
        head += env.head_hit() * dt
        near = (q < env.q_lo + margin) | (q > env.q_hi - margin)
        limits += near.any(1) * dt
        peak = np.maximum(peak, tau.max(1))
        speed = np.maximum(speed, np.abs(env.servo_qvel()).max(1))
        current += tau.sum(1) / steps
    up_now = stood_for > 0.0
    rows = []
    for k in range(len(START_KINDS)):
        s = kind == k
        if not s.any():
            continue
        t = stood_at[s & ~np.isnan(stood_at)]
        rows.append((START_KINDS[k], s.sum(), up_now[s].mean(), np.median(t) if len(t) else np.nan,
                     head[s].mean(), peak[s].mean(), current[s].mean(), limits[s].mean(), speed[s].mean()))
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="+", help="get-up ONNX files (globs work)")
    p.add_argument("--rollover", help="roll-over ONNX for ducks on their back (as skills.py --rollover)")
    p.add_argument("--ducks", type=int, default=240)
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--playground")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = p.parse_args(argv)
    cls = envs.make("getup_gentle")
    cfg = cls.default_config()
    cfg.override(a.set)
    cfg.episode_length = 10**9
    env = cls(a.ducks, cfg, playground=a.playground, seed=a.seed)
    files = [f for pat in a.policies for f in sorted(glob.glob(pat)) or [pat]]
    print(f"{a.ducks} ducks, {a.seconds:.0f} s each" + (f", roll-over {a.rollover}" if a.rollover else ""))
    head = f"    {'start':10s} {'ducks':>5s} {'up':>5s} {'time':>5s} {'head':>5s} {'peak':>5s} {'sum|tau|':>8s} {'limits':>6s} {'speed':>5s}"
    for f in files:
        print(f)
        print(head)
        for r in run(env, f, a.rollover, a.seconds, a.seed):
            print(f"    {r[0]:10s} {r[1]:5d} {r[2]:5.0%} {r[3]:5.1f} {r[4]:5.1f} {r[5]:5.2f} {r[6]:8.2f} {r[7]:6.1f} {r[8]:5.1f}")


if __name__ == "__main__":
    main()
