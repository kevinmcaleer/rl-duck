"""Evaluate sit or getup ONNX in sim: python eval_ground.py sit|getup file.onnx [...]"""
import sys, numpy as np, jax, jax.numpy as jp, onnxruntime as ort
from mujoco_playground._src.collision import geoms_colliding
kind = sys.argv[1]
if kind == "sit":
    from playground.open_duck_mini_v2 import sit; env = sit.Sit(); steps = 300
else:
    from playground.open_duck_mini_v2 import getup; env = getup.GetUp(); steps = 400
reset = jax.jit(jax.vmap(env.reset)); step = jax.jit(jax.vmap(env.step))
N = 64
def measures(d):
    head = jp.any(jp.array([geoms_colliding(d, g, env._floor_geom_id) for g in env._no_touch]))
    feet = jp.array([geoms_colliding(d, g, env._floor_geom_id) for g in env._feet_geom_id])
    out = dict(seat=env.seated(d), lean=env.lean_back(d), soles=jp.mean(env.sole_forward(d)), head=head)
    if kind == "getup":
        out.update(up=env.upright(d), h=env.height_frac(d), feet=jp.all(feet))
    return out
meas = jax.jit(jax.vmap(measures))
for f in sys.argv[2:]:
    sess = ort.InferenceSession(f, providers=["CPUExecutionProvider"]); name = sess.get_inputs()[0].name
    s = reset(jax.random.split(jax.random.PRNGKey(7), N)); hist = []
    for t in range(steps):
        obs = np.asarray(s.obs["state"], np.float32)
        a = np.concatenate([sess.run(None, {name: o[None]})[0] for o in obs])
        s = step(s, jp.asarray(a))
        if t >= steps - 50: hist.append({k: np.asarray(v, float) for k, v in meas(s.data).items()})
    m = {k: np.mean([h[k] for h in hist], axis=0) for k in hist[0]}
    print(f.split("/")[-1])
    if kind == "sit":
        print(f"  seated {m['seat'].mean():.0%}  lean {np.degrees(m['lean'].mean()):.0f} deg  soles fwd {m['soles'].mean():.2f}  head on floor {m['head'].mean():.0%}")
    else:
        kinds = np.asarray(s.info["start_kind"])
        for k, n in enumerate(getup.START_KINDS):
            sel = kinds == k
            if sel.any():
                standing = ((m['up'] > 0.8) & (m['h'] > 0.92) & (m['feet'] > 0.5))[sel]
                print(f"  {n:10} n={sel.sum():2}  standing at end {standing.mean():.0%}  upright {m['up'][sel].mean():.2f}")
