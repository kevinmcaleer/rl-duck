"""Measure how big the steps are: stride length, foot lift and cadence (64 ducks).

    JAX_PLATFORMS=cpu uv run python gait_size.py ENV VX a.onnx [b.onnx ...]

ENV is joystick or bigstep. Walks forward at VX m/s for 10 s and reports,
per foot, the mean distance between touchdowns (stride), the mean highest
point of the sole above its standing height, steps per second, and how many
ducks fell. Ducks that fell are left out of the gait numbers.
"""
import importlib
import sys

import jax
import jax.numpy as jp
import numpy as np
import onnxruntime as ort

N, SECONDS = 64, 10.0
name, vx = sys.argv[1], float(sys.argv[2])
if name == "joystick":
    from playground.open_duck_mini_v2 import joystick as mod
    env = mod.Joystick(task="flat_terrain_backlash")
else:
    mod = importlib.import_module(f"playground.open_duck_mini_v2.{name}")
    env = mod.BigStep()
reset = jax.jit(jax.vmap(env.reset))
step = jax.jit(jax.vmap(env.step))
steps = int(SECONDS / env.dt)
sites = np.array(env._feet_site_id)
for f in sys.argv[3:]:
    sess = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    s = reset(jax.random.split(jax.random.PRNGKey(3), N))
    fell = np.zeros(N, bool)
    pos, contact = [], []
    for t in range(steps):
        s.info["command"] = jp.broadcast_to(jp.array([vx, 0, 0, 0, 0, 0, 0.0]), (N, 7))
        obs = np.asarray(s.obs["state"], np.float32)
        a = np.concatenate([sess.run(None, {inp: o[None]})[0] for o in obs])
        s = step(s, jp.asarray(a))
        fell |= np.asarray(s.done) > 0
        pos.append(np.asarray(s.data.site_xpos[:, sites]))  # (N, 2, 3)
        contact.append(np.asarray(s.info["last_contact"]))  # (N, 2)
    pos, contact = np.stack(pos), np.stack(contact)  # (T, N, 2, 3), (T, N, 2)
    strides, lifts, n_steps = [], [], 0
    ok = np.where(~fell)[0]
    for d in ok:
        for foot in range(2):
            c = contact[50:, d, foot]  # skip the first second
            p = pos[50:, d, foot]
            ground = np.median(p[c, 2]) if c.any() else 0.0
            downs = np.where(c[1:] & ~c[:-1])[0] + 1
            ups = np.where(~c[1:] & c[:-1])[0] + 1
            for i in range(1, len(downs)):
                strides.append(np.linalg.norm(p[downs[i], :2] - p[downs[i - 1], :2]))
            for u in ups:
                nxt = downs[downs > u]
                if len(nxt):
                    lifts.append(p[u:nxt[0], 2].max() - ground)
            n_steps += len(downs)
    secs = (steps - 50) * env.dt * max(len(ok), 1)
    print(f"{f.split('/')[-1]}: fell {fell.mean():.0%}, stride {np.mean(strides) * 100:.1f} cm, "
          f"foot lift {np.mean(lifts) * 100:.1f} cm, {n_steps / secs:.2f} steps/s")
