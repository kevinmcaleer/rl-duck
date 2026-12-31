"""Load the Open Duck Mini v2 model from an Open_Duck_Playground clone.

The Playground's XML, meshes and reference-motion data are used as they are,
so the model is the one the RunPod runs train on. The rl-duck changes that
apply.py makes to the files there (trunk mass of the weighed duck) are made on
the loaded model instead, so the clone can stay untouched.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

TASK_XML = {
    "flat_terrain": "scene_flat_terrain.xml",
    "flat_terrain_backlash": "scene_flat_terrain_backlash.xml",
    "rough_terrain_backlash": "scene_rough_terrain_backlash.xml",
}

# The weighed duck (rl-duck M1): 2.1846 kg vs 2.1071 kg in the MJCF, the
# difference sits on the trunk (battery and electronics).
REAL_MASS_KG = 2.1846
MJCF_MASS_KG = 2.1071

ROOT_BODY = "trunk_assembly"
FEET_SITES = ("left_foot", "right_foot")
FEET_GEOMS = ("left_foot_bottom_tpu", "right_foot_bottom_tpu")


def find_playground(path: str | os.PathLike | None = None) -> Path:
    """The Open_Duck_Playground clone: the argument, $DUCK_PLAYGROUND, or ../Open_Duck_Playground."""
    candidates = [path, os.environ.get("DUCK_PLAYGROUND")]
    here = Path(__file__).resolve()
    candidates += [here.parents[i] / "Open_Duck_Playground" for i in range(2, 6)]
    candidates += [Path.home() / "Open_Duck_Playground"]
    for c in candidates:
        if c and (Path(c) / "playground" / "open_duck_mini_v2" / "xmls").is_dir():
            return Path(c).resolve()
    raise FileNotFoundError(
        "Can't find Open_Duck_Playground. Clone it next to rl-duck "
        "(git clone https://github.com/apirrone/Open_Duck_Playground) "
        "or set DUCK_PLAYGROUND=/path/to/it."
    )


def duck_dir(playground: Path) -> Path:
    return playground / "playground" / "open_duck_mini_v2"


BODY_BOXES = (
    "trunk_assembly",
    "hip_roll_assembly", "left_roll_to_pitch_assembly",
    "knee_and_ankle_assembly", "knee_and_ankle_assembly_2",
    "hip_roll_assembly_2", "right_roll_to_pitch_assembly",
    "knee_and_ankle_assembly_3", "knee_and_ankle_assembly_4",
    "neck_pitch_assembly", "head_pitch_to_yaw", "neck_yaw_assembly", "head_assembly",
)


def build_spec(
    playground: Path,
    task: str = "flat_terrain_backlash",
    real_mass: bool = True,
    body_collision: bool = False,
) -> mujoco.MjSpec:
    xml = duck_dir(playground) / "xmls" / TASK_XML[task]
    spec = mujoco.MjSpec.from_file(str(xml))
    if real_mass:
        trunk = spec.body(ROOT_BODY)
        trunk.mass = trunk.mass + (REAL_MASS_KG - MJCF_MASS_KG)
    if body_collision:
        add_body_boxes(spec)
    for geom in FEET_GEOMS:
        add_floor_contact(spec, geom)
    return spec


def build_hanging_spec(playground: Path, real_mass: bool = True) -> mujoco.MjSpec:
    """The duck held by its body with the legs hanging free, as for the servo test moves."""
    spec = build_spec(playground, "flat_terrain_backlash", real_mass)
    spec.delete(spec.joint("floating_base"))
    for key in list(spec.keys):  # the home keyframe has the free joint's 7 numbers
        spec.delete(key)
    spec.body("base").pos = [0, 0, 0.6]
    return spec


def add_floor_contact(spec: mujoco.MjSpec, geom: str) -> None:
    """Sensor <geom>_floor: (contacts found, deepest distance) between geom and the floor.

    A touch counts when found > 0 and distance < 0, as MJX's geoms_colliding.
    """
    s = spec.add_sensor(
        name=f"{geom}_floor",
        type=mujoco.mjtSensor.mjSENS_CONTACT,
        objtype=mujoco.mjtObj.mjOBJ_GEOM,
        objname=geom,
        reftype=mujoco.mjtObj.mjOBJ_GEOM,
        refname="floor",
    )
    s.intprm[0] = (1 << int(mujoco.mjtConDataField.mjCONDATA_FOUND)) | (
        1 << int(mujoco.mjtConDataField.mjCONDATA_DIST)
    )
    s.intprm[1] = 1  # reduce: the deepest contact
    s.intprm[2] = 1


def add_body_boxes(spec: mujoco.MjSpec) -> None:
    """Give every link a box the floor can touch (rl-duck common/body_collision.py).

    Upstream only the soles collide, so a fallen or sitting duck sinks
    through the floor. Each link gets the bounding box of its visual meshes
    (antennas left out), colliding with the floor only (contype 0 /
    conaffinity 2, floor contype 3). Links have explicit inertials, so the
    boxes add no mass.
    """
    m = spec.copy().compile()
    for name in BODY_BOXES:
        b = m.body(name).id
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            if "antenna" in m.mesh(mid).name:
                continue
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            pts.append(v @ R.reshape(3, 3).T + m.geom_pos[g])
        if not pts:
            continue
        pts = np.concatenate(pts)
        lo, hi = pts.min(0), pts.max(0)
        spec.body(name).add_geom(
            name=f"{name}_box",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(lo + hi) / 2,
            size=np.maximum((hi - lo) / 2, 0.003),
            contype=0,
            conaffinity=2,
            group=3,
            friction=[0.6, 0.005, 0.0001],
            condim=3,
        )
    spec.geom("floor").contype = 3


@dataclass
class DuckIndex:
    """Addresses into qpos, qvel and sensordata, worked out once from the model."""

    model: mujoco.MjModel

    def __post_init__(self) -> None:
        m = self.model
        self.nu = m.nu
        self.actuator_names = [m.actuator(i).name for i in range(m.nu)]
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.free_qpos = int(m.jnt_qposadr[free[0]])
        self.free_qvel = int(m.jnt_dofadr[free[0]])
        joint_ids = [m.joint(n).id for n in self.actuator_names]
        self.act_qpos = np.array([m.jnt_qposadr[j] for j in joint_ids])
        self.act_qvel = np.array([m.jnt_dofadr[j] for j in joint_ids])
        # Backlash joints: actuators without one read 0 (as the Playground does).
        names = {m.joint(j).name for j in range(m.njnt)}
        self.backlash_qpos = np.array(
            [m.joint(n + "_backlash").qposadr[0] if n + "_backlash" in names else -1
             for n in self.actuator_names]
        )
        self.has_backlash = self.backlash_qpos >= 0
        self.torso_body = m.body(ROOT_BODY).id
        self.imu_site = m.site("imu").id
        self.feet_sites = np.array([m.site(s).id for s in FEET_SITES])
        self.floor_geom = m.geom("floor").id

    def sensor(self, name: str) -> slice:
        s = self.model.sensor(name)
        return slice(int(s.adr[0]), int(s.adr[0] + s.dim[0]))
