"""Export the Open Duck Mini v2 MuJoCo model to web/duck_model.json for the calibration page.

Run once on a computer with MuJoCo (not needed on the Pi; the JSON is committed):

    pip install mujoco
    git clone https://github.com/apirrone/Open_Duck_Playground
    python export_model.py Open_Duck_Playground/playground/open_duck_mini_v2/xmls/scene_flat_terrain.xml

It writes the body tree (positions, quaternions, hinge axes and ranges) and the
visual meshes as MuJoCo compiled them, so the page can pose the duck exactly as
the simulator would for the same joint angles.
"""

import base64
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "web", "duck_model.json")


def b64(arr, dtype):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode()


def main(xml):
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)

    meshes = {}
    for i in range(m.nmesh):
        va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]
        fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
        meshes[m.mesh(i).name] = {
            "verts": b64(m.mesh_vert[va:va + vn], np.float32),
            "faces": b64(m.mesh_face[fa:fa + fn], np.uint16),
        }

    bodies = []
    for b in range(1, m.nbody):
        body = {
            "name": m.body(b).name,
            "parent": int(m.body_parentid[b]) - 1,  # -1 = root
            "pos": m.body_pos[b].tolist(),
            "quat": m.body_quat[b].tolist(),  # w x y z
            "joint": None,
            "geoms": [],
        }
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                # a free body is placed by qpos ("base" below), not by its body_pos
                body["pos"], body["quat"] = [0, 0, 0], [1, 0, 0, 0]
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                body["joint"] = {
                    "name": m.joint(j).name,
                    "pos": m.jnt_pos[j].tolist(),
                    "axis": m.jnt_axis[j].tolist(),
                    "range": m.jnt_range[j].tolist(),
                }
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if m.geom_group[g] != 2:  # visual meshes only
                continue
            mat = m.geom_matid[g]
            rgba = (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).tolist()
            body["geoms"].append({
                "mesh": m.mesh(m.geom_dataid[g]).name,
                "pos": m.geom_pos[g].tolist(),
                "quat": m.geom_quat[g].tolist(),
                "rgba": rgba,
                "material": m.material(mat).name if mat >= 0 else "",
            })
        bodies.append(body)

    # Standing pose of the floating base, so the duck stands on the grid.
    base_pos = d.qpos[:3].tolist()
    base_quat = d.qpos[3:7].tolist()
    home = {m.joint(j).name: float(d.qpos[m.jnt_qposadr[j]])
            for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}

    out = {"source": os.path.basename(xml), "meshes": meshes, "bodies": bodies,
           "base": {"pos": base_pos, "quat": base_quat}, "home": home}
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {OUT} ({os.path.getsize(OUT) // 1024} KB, {len(bodies)} bodies, {m.nmesh} meshes)")


if __name__ == "__main__":
    main(sys.argv[1])
