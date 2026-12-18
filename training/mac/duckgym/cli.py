"""duckgym: train the Open Duck Mini walking policy on a Mac (or any CPU).

  python -m duckgym bench                          how fast is this machine?
  python -m duckgym train walk_m1 --preset m1      start a run in runs/walk_m1
  python -m duckgym train walk_m1                  same name again = resume
  python -m duckgym eval runs/walk_m1/checkpoints/best.onnx
  python -m duckgym eval BEST_WALK_ONNX_2.onnx     score upstream's policy the same way
  mjpython -m duckgym view runs/walk_m1/checkpoints/best.onnx
  python -m duckgym export runs/walk_m1/checkpoints/step_000150000000.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .config import RunConfig, preset


def cmd_bench(a):
    from .config import EnvConfig
    from .env import BatchDuckEnv, _performance_cores

    cores = _performance_cores()
    threads = a.threads or sorted({1, max(1, cores // 2), cores})
    print(f"Performance cores detected: {cores}. Random actions, full env (noise, pushes, rewards).")
    print(f"{'envs':>6} {'threads':>8} {'env steps/s':>12}  {'150M steps':>11}")
    for n in a.envs:
        for t in threads:
            env = BatchDuckEnv(EnvConfig(), n, playground=a.playground, threads=t, seed=0)
            env.reset()
            rng = np.random.default_rng(0)
            act = lambda: rng.uniform(-1, 1, (n, 14)) * 0.3
            for _ in range(5):
                env.step(act())
            k, t0 = 0, time.time()
            while time.time() - t0 < a.seconds:
                env.step(act())
                k += 1
            sps = n * k / (time.time() - t0)
            env.close()
            print(f"{n:>6} {t:>8} {sps:>12,.0f}  {150e6 / sps / 3600:>9.1f} h", flush=True)
    print("Training adds the network forward pass and PPO updates on top (typically +20-40%).")


def run_dir_for(name: str, root: str) -> Path:
    return Path(root) / name


def cmd_train(a):
    from .ppo import Trainer

    run_dir = run_dir_for(a.name, a.runs)
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        cfg = RunConfig.load(cfg_path)
        print(f"Existing run {run_dir}: using its config.json")
    else:
        cfg = preset(a.preset)
        if a.config:
            cfg = RunConfig.from_dict(json.loads(Path(a.config).read_text()))
    if a.steps:
        cfg.ppo.total_steps = int(float(a.steps))
    if a.envs:
        cfg.ppo.num_envs = a.envs
    if a.threads:
        cfg.threads = a.threads
    if a.task:
        cfg.env.task = a.task
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(cfg.to_json())
    trainer = Trainer(cfg, run_dir, playground=a.playground)
    latest = Trainer.latest_checkpoint(run_dir)
    if latest:
        trainer.load(latest)
    trainer.train()


def cmd_eval(a):
    from .evaluate import evaluate, print_report

    for p in a.policies:
        rep = evaluate(Path(p), seconds=a.seconds, repeats=a.repeats, playground=a.playground,
                       noise=a.noise, randomize=a.randomize, pushes=a.pushes)
        print_report(rep)
        if a.json:
            Path(a.json).write_text(json.dumps(rep, indent=2))


def cmd_view(a):
    from .view import view

    view(Path(a.policy), playground=a.playground)


def cmd_export(a):
    import torch

    from .export import check_onnx, export_onnx
    from .ppo import Actor, RunningNorm

    s = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = RunConfig.from_dict(s["config"])
    actor = Actor(101, 14, cfg.ppo.hidden)
    actor.load_state_dict(s["actor"])
    norm = RunningNorm(101)
    norm.load(s["obs_norm"])
    out = Path(a.out or Path(a.checkpoint).with_suffix(".onnx"))
    export_onnx(actor, norm, out)
    err = check_onnx(out, actor, norm)
    print(f"Wrote {out} (max difference from PyTorch: {err:.2e})")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="duckgym", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--playground", help="path to Open_Duck_Playground (default: search nearby)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="measure env steps/s for different batch and thread counts")
    b.add_argument("--envs", type=int, nargs="+", default=[256, 1024])
    b.add_argument("--threads", type=int, nargs="+")
    b.add_argument("--seconds", type=float, default=10)
    b.set_defaults(fn=cmd_bench)

    t = sub.add_parser("train", help="start or resume a run")
    t.add_argument("name")
    t.add_argument("--preset", default="upstream", help="upstream | m1 | standing")
    t.add_argument("--config", help="a config.json to start from")
    t.add_argument("--steps", help="total env steps, e.g. 150e6")
    t.add_argument("--envs", type=int)
    t.add_argument("--threads", type=int)
    t.add_argument("--task", help="flat_terrain | flat_terrain_backlash | rough_terrain_backlash")
    t.add_argument("--runs", default="runs")
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval", help="score policies on fixed commands")
    e.add_argument("policies", nargs="+")
    e.add_argument("--seconds", type=float, default=20)
    e.add_argument("--repeats", type=int, default=4)
    e.add_argument("--noise", action="store_true")
    e.add_argument("--randomize", action="store_true")
    e.add_argument("--pushes", action="store_true")
    e.add_argument("--json")
    e.set_defaults(fn=cmd_eval)

    v = sub.add_parser("view", help="watch a policy in the MuJoCo viewer (use mjpython on macOS)")
    v.add_argument("policy")
    v.set_defaults(fn=cmd_view)

    x = sub.add_parser("export", help="checkpoint .pt -> ONNX for the Pi")
    x.add_argument("checkpoint")
    x.add_argument("--out")
    x.set_defaults(fn=cmd_export)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
