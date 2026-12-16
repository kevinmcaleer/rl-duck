"""Compare walk policies under the M6 shoves: how many fall in 20 s.

    JAX_PLATFORMS=cpu uv run python walk_balance.py a.onnx [b.onnx ...]
Run inside a Playground clone with balance.py applied.
"""
import sys

import jax
import jax.numpy as jp
import numpy as np
import onnxruntime as ort
from playground.open_duck_mini_v2 import joystick

N, STEPS = 64, 1000
env = joystick.Joystick(task="flat_terrain_backlash")
reset = jax.jit(jax.vmap(env.reset))
step = jax.jit(jax.vmap(env.step))
for f in sys.argv[1:]:
    sess = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    s = reset(jax.random.split(jax.random.PRNGKey(5), N))
    fell = np.zeros(N, bool)
    for t in range(STEPS):
        s.info["command"] = jp.broadcast_to(jp.array([0.1, 0, 0, 0, 0, 0, 0.0]), (N, 7))
        obs = np.asarray(s.obs["state"], np.float32)
        a = np.concatenate([sess.run(None, {name: o[None]})[0] for o in obs])
        s = step(s, jp.asarray(a))
        fell |= np.asarray(s.done) > 0
    print(f"{f.split('/')[-1]}: fell within 20 s {fell.mean():.0%}")
