"""Train a duck policy on this Mac.

    python -m duckmac.train --env walk --run walk_mac1
    python -m duckmac.train --env walk_m6 --run walk_m6c --from ~/duck-policies/walk_m6b.onnx --steps 100M
    python -m duckmac.train --env posture --run posture_test --steps 20M --envs 2048

Runs go in checkpoints/<run>/ (change with --out): an ONNX file (for the Pi)
and a .pt file (to continue) at 15 points of the run, named
<date>_<step>.onnx as the RunPod runs, plus progress.csv and config.json.

Starting a run whose folder already has a .pt file carries on from the
newest one. --from starts from another policy instead: a run name, a .pt
file, or any policy .onnx (from RunPod or from here); the value net then
learns for a few iterations before the policy moves.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, fields
from pathlib import Path

import torch

from . import envs
from .networks import ActorCritic
from .onnx_io import import_onnx
from .ppo import PPOConfig, Trainer


def parse_steps(text: str) -> int:
    t = text.strip().upper().replace("_", "")
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(t[-1:], 1)
    return int(float(t[:-1] if t[-1:] in "KMB" else t) * mult)


def newest(folder: Path, pattern: str) -> Path | None:
    files = sorted(folder.glob(pattern), key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    return files[-1] if files else None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="walk", help=f"one of {', '.join(sorted(envs.ENVS))}")
    p.add_argument("--run", required=True, help="run name: checkpoints/<run>/")
    p.add_argument("--out", default="checkpoints", help="folder for runs")
    p.add_argument("--steps", default="300M", help="environment steps, e.g. 300M (default)")
    p.add_argument("--envs", type=int, default=8192, help="ducks simulated at once (default 8192)")
    p.add_argument("--from", dest="start_from", help="start from a run name, .pt or .onnx")
    p.add_argument("--critic-warmup", type=int, default=20,
                   help="value-only iterations after --from an .onnx (default 20)")
    p.add_argument("--playground", help="Open_Duck_Playground clone (default: found nearby or $DUCK_PLAYGROUND)")
    p.add_argument("--device", default="auto", help="learner device: auto (mps on a Mac), mps, cpu")
    p.add_argument("--threads", type=int, default=0, help="physics threads (default: all cores)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--real-servos", action="store_true",
                   help="closer servo model: supply voltage, shared battery sag, load friction (servo.model=real)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="env settings, e.g. push.enable=False reward_scales.alive=10")
    p.add_argument("--ppo", nargs="*", default=[], metavar="KEY=VALUE",
                   help="PPO settings, e.g. learning_rate=1e-4 entropy_cost=0.01")
    a = p.parse_args(argv)

    env_cls = envs.make(a.env)
    cfg = env_cls.default_config()
    if a.real_servos:
        cfg.servo.model = "real"
    cfg.override(a.set)
    ppo = PPOConfig(num_timesteps=parse_steps(a.steps), num_envs=a.envs, seed=a.seed)
    types = {f.name: f.type for f in fields(PPOConfig)}
    for item in a.ppo:
        k, _, v = item.partition("=")
        if k not in types:
            sys.exit(f"Unknown PPO setting {k}. Known: {', '.join(types)}")
        setattr(ppo, k, int(float(v)) if types[k] in (int, "int") else float(v))
    ppo.batch_size = max(1, ppo.num_envs // ppo.num_minibatches)

    out = Path(a.out).expanduser() / a.run
    out.mkdir(parents=True, exist_ok=True)

    print(f"Building {a.envs} ducks ({a.env}, {cfg.task}) ...")
    env = env_cls(a.envs, cfg, playground=a.playground, seed=a.seed, nthread=a.threads)
    obs, priv = env.observe_all()
    net = ActorCritic(obs.shape[1], priv.shape[1], env.action_size)
    start_step, opt_state = 0, None

    own = newest(out, "*.pt")
    src = None
    if own is not None:
        src = own
        print(f"Carrying on from {own}")
    elif a.start_from:
        s = Path(a.start_from).expanduser()
        if not s.exists():
            run_dir = Path(a.out).expanduser() / a.start_from
            s = newest(run_dir, "*.pt") or newest(run_dir, "*.onnx")
            if s is None:
                sys.exit(f"--from {a.start_from}: no such file or run with checkpoints")
        src = s
        print(f"Starting from {s}")
    if src is not None and src.suffix == ".pt":
        ck = torch.load(src, map_location="cpu", weights_only=False)
        if tuple(ck["sizes"]) != (net.obs_size, net.priv_size, net.action_size):
            if src == own:
                sys.exit(f"{src} was made for other observation sizes {ck['sizes']}")
            # another env's checkpoint: take the policy, start a new value net
            policy = {k: v for k, v in ck["net"].items() if k.startswith(("policy.", "obs_norm."))}
            net.load_state_dict(policy, strict=False)
            ppo.critic_warmup_iters = a.critic_warmup
        else:
            net.load_state_dict(ck["net"])
        if src == own:
            start_step, opt_state = ck["step"], ck["optimizer"]
    elif src is not None and src.suffix == ".onnx":
        import_onnx(src, net)
        ppo.critic_warmup_iters = a.critic_warmup

    (out / "config.json").write_text(
        json.dumps({"env": a.env, "env_config": cfg, "ppo": asdict(ppo), "from": str(src or ""),
                    "argv": sys.argv}, indent=2, default=str)
    )
    trainer = Trainer(env, ppo, out, device=a.device, net=net, start_step=start_step,
                      optimizer_state=opt_state, env_name=a.env, env_config=cfg)
    last = trainer.train()
    print(f"Done. Newest policy: {last}")


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    main()
