"""Play reference joint angles as servo targets on the free-standing duck (CPU)."""
import sys, numpy as np, mujoco
from playground.common.poly_reference_motion_numpy import PolyReferenceMotion as P
from playground.open_duck_mini_v2 import constants
pkl, vx = sys.argv[1], float(sys.argv[2])
p = P(pkl)
m = mujoco.MjModel.from_xml_path(str(constants.task_to_xml("flat_terrain_backlash")))
d = mujoco.MjData(m)
d.qpos[:] = m.keyframe("home").qpos; d.ctrl[:] = m.keyframe("home").ctrl
mujoco.mj_forward(m, d)
HOLD = len(sys.argv) > 3
base0 = d.qpos[:7].copy(); base0[2] += 0.05
idx = [0,1,2,3,4,5,6,7,8,11,12,13,14,15]  # skip antennas 9,10
feet = [m.site(n).id for n in ("left_foot", "right_foot")] if m.nsite else []
sub = int(0.02 / m.opt.timestep)
zs, ref_lift, xs = [], [], []
tgt_err = []
for t in range(500):
    r = np.asarray(p.get_reference_motion(vx, 0, 0, t % p.nb_steps_in_period))
    tgt = r[:16][idx]
    d.ctrl[:] = tgt
    for _ in range(sub):
        mujoco.mj_step(m, d)
        if HOLD:
            d.qpos[:7] = base0; d.qvel[:6] = 0
    q = np.array([d.qpos[m.jnt_qposadr[m.joint(n).id]] for n in ["left_hip_pitch","left_knee","left_ankle"]])
    tgt_err.append(np.abs(q - tgt[2:5]))
    zs.append([d.site_xpos[s][2] for s in feet]); xs.append(d.qpos[0])
zs = np.array(zs)
print(("HELD " if HOLD else "") + f"{pkl.split('/')[-1]} vx {vx}: period {p.nb_steps_in_period}, trunk z end {d.qpos[2]:.3f}, moved x {xs[-1]-xs[0]:.3f} m in 10 s,"
      f" foot lift L/R {np.ptp(zs[50:,0])*100:.1f}/{np.ptp(zs[50:,1])*100:.1f} cm,"
      f" ref knee swing {np.ptp([np.asarray(p.get_reference_motion(vx,0,0,i))[3] for i in range(p.nb_steps_in_period)]):.2f} rad,"
      f" mean |err| hip/knee/ankle {np.round(np.mean(tgt_err[50:],0),3)}")
