"""Score policies on one of the new skills in sim (64 ducks).

    JAX_PLATFORMS=cpu uv run python skill_eval.py ENV SECONDS a.onnx [b.onnx ...]

ENV is stand, safefall, rough, express, lookat, oneleg or jump (installed in the
Playground clone this runs in). For each policy it prints:
  fell      - ducks whose episode ended (fell over) within SECONDS
  head hit  - safefall: ducks whose head or neck touched the floor
  the mean of every reward and cost term while the duck was still up
Commands come from the env itself (stand, express, lookat) or are a slow
walk forward (rough).
"""
import importlib
import sys

import jax
import jax.numpy as jp
import numpy as np
import onnxruntime as ort

CLASSES = {"stand": "PushStand", "safefall": "SafeFall", "rough": "RoughWalk",
           "express": "Express", "lookat": "LookAt", "oneleg": "OneLeg", "jump": "Jump"}
N = 64
name, seconds = sys.argv[1], float(sys.argv[2])
env = getattr(importlib.import_module(f"playground.open_duck_mini_v2.{name}"), CLASSES[name])()
reset = jax.jit(jax.vmap(env.reset))
step = jax.jit(jax.vmap(env.step))
steps = int(seconds / env.dt)
for f in sys.argv[3:]:
    sess = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    s = reset(jax.random.split(jax.random.PRNGKey(5), N))
    fell = np.zeros(N, bool)
    head = np.zeros(N, bool)
    sums, count = {}, 0
    for t in range(steps):
        if name == "rough":
            s.info["command"] = jp.broadcast_to(jp.array([0.1, 0, 0, 0, 0, 0, 0.0]), (N, 7))
        if name in ("oneleg", "jump"):
            # Always asking for the trick: oneleg lifts the left foot in half the ducks, the right in the rest.
            side = jp.where(jp.arange(N) < N // 2, 1.0, -1.0) if name == "oneleg" else jp.ones(N)
            s.info["command"] = jp.zeros((N, 7)).at[:, 1].set(side)
        obs = np.asarray(s.obs["state"], np.float32)
        a = np.concatenate([sess.run(None, {inp: o[None]})[0] for o in obs])
        s = step(s, jp.asarray(a))
        fell |= np.asarray(s.done) > 0
        up = ~fell
        for k, v in s.metrics.items():
            if k.startswith(("reward/", "cost/")):
                v = np.asarray(v)
                sums[k] = sums.get(k, 0.0) + (v * up).sum()
        count += up.sum()
        if name == "safefall":
            head |= np.asarray(s.metrics["cost/head_contact"]) > 0
    line = f"{f.split('/')[-1]}: fell {fell.mean():.0%}"
    if name == "safefall":
        line += f", head hit {head.mean():.0%}"
    print(line)
    print("   ", {k: round(float(v / max(count, 1)), 3) for k, v in sorted(sums.items())})
