"""Roll over from the back with the roll-over policy (6 s), then get up (8 s).

    JAX_PLATFORMS=cpu uv run python roll_then_up.py rollover.onnx [getup.onnx]
"""
import sys

import jax
import jax.numpy as jp
import numpy as np
import onnxruntime as ort
from mujoco_playground._src.collision import geoms_colliding
from playground.open_duck_mini_v2 import getup, rollover

N = 32
ro_env = rollover.Rollover()


def run(env, sess, s, steps):
    name = sess.get_inputs()[0].name
    step = jax.jit(jax.vmap(env.step))
    for _ in range(steps):
        obs = np.asarray(s.obs["state"], np.float32)
        a = np.concatenate([sess.run(None, {name: o[None]})[0] for o in obs])
        s = step(s, jp.asarray(a))
    return s


s = jax.jit(jax.vmap(ro_env.reset))(jax.random.split(jax.random.PRNGKey(1), N))
s = run(ro_env, ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]), s, 300)
f = np.asarray(jax.vmap(ro_env.forward_up)(s.data))
print(f"off its back after roll-over: {(f < rollover.ROLLED).mean():.0%}  (forward-up mean {f.mean():.2f})")

if len(sys.argv) > 2:
    up_env = getup.GetUp()
    u = jax.jit(jax.vmap(up_env.reset))(jax.random.split(jax.random.PRNGKey(2), N))
    joints = jax.vmap(up_env.get_actuator_joints_qpos)(s.data.qpos)
    info = dict(u.info)
    info["policy_targets"] = joints
    info["motor_targets"] = joints

    def obs1(d, inf):
        c = jp.array([geoms_colliding(d, g, up_env._floor_geom_id) for g in up_env._feet_geom_id])
        return up_env._get_obs(d, inf, c)

    u = u.replace(data=s.data, info=info)
    u = u.replace(obs=jax.jit(jax.vmap(obs1))(u.data, info))
    u = run(up_env, ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]), u, 400)
    up = np.asarray(jax.vmap(up_env.upright)(u.data))
    h = np.asarray(jax.vmap(up_env.height_frac)(u.data))
    print(f"standing after roll-over + get-up: {((up > 0.8) & (h > 0.92)).mean():.0%}")
