"""Sit with the sit policy for 6 s, then switch to the get-up policy for 8 s."""
import sys, numpy as np, jax, jax.numpy as jp, onnxruntime as ort
from playground.open_duck_mini_v2 import sit, getup
sit_env, up_env = sit.Sit(), getup.GetUp()
N = 32
def run(env, sess, s, steps):
    name = sess.get_inputs()[0].name; step = jax.jit(jax.vmap(env.step))
    for t in range(steps):
        obs = np.asarray(s.obs["state"], np.float32)
        a = np.concatenate([sess.run(None, {name: o[None]})[0] for o in obs])
        s = step(s, jp.asarray(a))
    return s
s_sess = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
u_sess = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"])
s = jax.jit(jax.vmap(sit_env.reset))(jax.random.split(jax.random.PRNGKey(1), N))
s = run(sit_env, s_sess, s, 300)
seated = np.asarray(jax.vmap(sit_env.seated)(s.data)); print("seated after sit:", seated.mean())
u = jax.jit(jax.vmap(up_env.reset))(jax.random.split(jax.random.PRNGKey(2), N))
joints = jax.vmap(up_env.get_actuator_joints_qpos)(s.data.qpos)
info = dict(u.info); info["policy_targets"] = joints; info["motor_targets"] = joints
u = u.replace(data=s.data, info=info)
from mujoco_playground._src.collision import geoms_colliding
def obs1(d, inf):
    c = jp.array([geoms_colliding(d, g, up_env._floor_geom_id) for g in up_env._feet_geom_id])
    return up_env._get_obs(d, inf, c)
u = u.replace(obs=jax.jit(jax.vmap(obs1))(u.data, info))
u = run(up_env, u_sess, u, 400)
up = np.asarray(jax.vmap(up_env.upright)(u.data)); h = np.asarray(jax.vmap(up_env.height_frac)(u.data))
print("standing after get-up:", ((up > 0.8) & (h > 0.92)).mean(), "upright mean", up.mean().round(2))
