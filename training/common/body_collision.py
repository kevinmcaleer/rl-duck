"""Give the duck's body a shape the floor can touch.

Upstream only the two foot soles collide with the floor, which is fine for
walking but means a fallen or sitting duck sinks through it. This writes a
copy of the backlash model where every link also gets a box (the bounding
box of its visual meshes) that collides with the floor only, and registers
it as the task "flat_terrain_backlash_body".

    python training/common/body_collision.py /workspace/Open_Duck_Playground

The boxes use contype 0 / conaffinity 2 and the floor's contype becomes 3,
so boxes hit the floor but never each other or the feet. Every link has an
explicit <inertial>, so the boxes add no mass. Safe to run twice.
"""

import re
import sys
from pathlib import Path

import mujoco
import numpy as np

BODIES = [
    "trunk_assembly",
    "hip_roll_assembly", "left_roll_to_pitch_assembly",
    "knee_and_ankle_assembly", "knee_and_ankle_assembly_2",
    "hip_roll_assembly_2", "right_roll_to_pitch_assembly",
    "knee_and_ankle_assembly_3", "knee_and_ankle_assembly_4",
    "neck_pitch_assembly", "head_pitch_to_yaw", "neck_yaw_assembly", "head_assembly",
]
TASK = "flat_terrain_backlash_body"


def body_boxes(model_xml: Path):
    m = mujoco.MjModel.from_xml_path(str(model_xml))
    boxes = {}
    for name in BODIES:
        b = m.body(name).id
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            if "antenna" in m.mesh(mid).name:  # thin, springy: leave them out
                continue
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            pts.append(v @ R.reshape(3, 3).T + m.geom_pos[g])
        if not pts:
            continue
        pts = np.concatenate(pts)
        lo, hi = pts.min(0), pts.max(0)
        boxes[name] = ((lo + hi) / 2, np.maximum((hi - lo) / 2, 0.003))
    return boxes


def main(root: Path) -> None:
    duck = root / "playground" / "open_duck_mini_v2"
    xmls = duck / "xmls"
    src = xmls / "open_duck_mini_v2_backlash.xml"
    dst = xmls / "open_duck_mini_v2_backlash_body.xml"
    boxes = body_boxes(xmls / "scene_flat_terrain_backlash.xml")
    text = src.read_text()
    for name, (pos, size) in boxes.items():
        m = re.search(r'<body name="%s"[^>]*>' % re.escape(name), text)
        geom = (
            f'\n<geom name="{name}_box" type="box" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
            f'size="{size[0]:.5f} {size[1]:.5f} {size[2]:.5f}" contype="0" conaffinity="2" '
            f'group="3" friction="0.6" condim="3"/>'
        )
        text = text[: m.end()] + geom + text[m.end():]
    dst.write_text(text)
    print(f"  wrote {dst.name} with {len(boxes)} body boxes")

    scene = (xmls / "scene_flat_terrain_backlash.xml").read_text()
    scene = scene.replace('<include file="open_duck_mini_v2_backlash.xml"/>',
                          '<include file="open_duck_mini_v2_backlash_body.xml"/>')
    scene = scene.replace('type="plane" material="groundplane" contype="1"',
                          'type="plane" material="groundplane" contype="3"')
    assert "backlash_body" in scene and 'contype="3"' in scene
    (xmls / f"scene_{TASK}.xml").write_text(scene)
    print(f"  wrote scene_{TASK}.xml")

    const = duck / "constants.py"
    c = const.read_text()
    if TASK not in c:
        c = c.replace(
            '        "rough_terrain_backlash": ROUGH_TERRAIN_BACKLASH_XML,\n',
            '        "rough_terrain_backlash": ROUGH_TERRAIN_BACKLASH_XML,\n'
            f'        "{TASK}": ROOT_PATH / "xmls" / "scene_{TASK}.xml",\n',
        )
        assert TASK in c, "Upstream changed: can't register the task in constants.py"
        const.write_text(c)
        print(f"  registered task {TASK}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
