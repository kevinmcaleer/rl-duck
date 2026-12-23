"""Render a crowd of Open Duck Mini v2s replaying policies from different training stages.

Every stage loads one ONNX checkpoint, runs N ducks in parallel in MJX (the same
env the policy was trained in) and replays all of them in one MuJoCo scene, so
the video shows the whole crowd improving from step 0 to the final policy.

Run inside the Playground venv on the training pod (needs a GPU for MJX and EGL):

  cd /workspace/Open_Duck_Playground
  MUJOCO_GL=egl uv run python /workspace/rl-duck/training/render/render_learning.py \
      --run /workspace/checkpoints/walk_m1 --label "Learning to walk" \
      --ducks 144 --seconds 6 --out /workspace/videos/walk_m1.mp4

--stages picks how many checkpoints to show, spread from first to last.
--frames-only skips rendering and saves the rollouts (.npz) to check them.
"""

import argparse
import re
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import onnxruntime as ort

from playground.open_duck_mini_v2 import constants, joystick

# Command over a stage for the posture env: (start fraction, command).
POSTURE_SCHEDULE = [
    (0.0, [0, 0, 0, 0, 0, 0, 0]),  # home
    (0.2, [-1, 0, 0, 0, 0, 0, 0]),  # crouch
    (0.4, [1, 0, 0, 0, 0, 0, 0]),  # stand tall
    (0.6, [1, 0, 0, 0.8, -0.5, 0, 0]),  # tall, neck forward, head level
    (0.8, [-1, 0, 0, -0.3, 0.3, 0.8, 0]),  # crouch, neck back, look aside
]


ENV_CLASSES = {
    "posture": "Posture", "sit": "Sit", "getup": "GetUp", "rollover": "Rollover",
    "stand": "PushStand", "safefall": "SafeFall", "rough": "RoughWalk",
    "express": "Express", "lookat": "LookAt", "bigstep": "BigStep",
    "oneleg": "OneLeg", "jump": "Jump",
}
# Envs that make their own moving commands: don't overwrite them.
SELF_COMMANDED = ("express", "lookat")


def make_env(name, task):
    if name in ENV_CLASSES:
        import importlib
        mod = importlib.import_module(f"playground.open_duck_mini_v2.{name}")
        return getattr(mod, ENV_CLASSES[name])(task=task)
    return joystick.Joystick(task=task)


def command_at(schedule, frac):
    cmd = schedule[0][1]
    for start, c in schedule:
        if frac >= start:
            cmd = c
    return cmd


def pick_checkpoints(run: Path, stages: int) -> list[tuple[int, Path]]:
    found = []
    for f in run.glob("*.onnx"):
        m = re.search(r"_(\d+)\.onnx$", f.name)
        if m:
            found.append((int(m.group(1)), f))
    found.sort()
    if not found:
        raise SystemExit(f"No checkpoints in {run}")
    if len(found) <= stages:
        return found
    idx = np.unique(np.round(np.geomspace(1, len(found), stages)).astype(int) - 1)
    idx[0] = 0  # always include the untrained policy
    return [found[i] for i in idx]


def rollout(env, onnx_path: Path, ducks: int, steps: int, command, seed: int, schedule=None,
            self_commanded=False, grid=None):
    """Returns base+joint qpos for every duck and step: (steps, ducks, nq).

    grid: (ducks, 2) xy to stand each duck on, for uneven ground (the
    replay then adds no offsets of its own).
    """
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    state = reset(jax.random.split(jax.random.PRNGKey(seed), ducks))

    # Face every duck the same way (the env randomizes yaw), so the crowd reads.
    # Not for get-up, whose start states are fallen over on purpose.
    if not hasattr(env, "_bank"):
        qpos = state.data.qpos.at[:, 3:7].set(jp.array([1.0, 0.0, 0.0, 0.0]))
        state = state.replace(data=state.data.replace(qpos=qpos))
    if grid is not None:
        g = jp.asarray(grid)
        z = jax.vmap(env.ground_z)(g) + env._init_q[2] + 0.002
        qpos = state.data.qpos.at[:, 0:2].set(g).at[:, 2].set(z)
        state = state.replace(data=state.data.replace(qpos=qpos))
    frames = []
    for t in range(steps):
        c = command_at(schedule, t / steps) if schedule else command
        cmd = jp.broadcast_to(jp.asarray(c, dtype=jp.float32), (ducks, 7))
        if not self_commanded:
            state.info["command"] = cmd
        obs = np.asarray(state.obs["state"], dtype=np.float32)
        # The exported ONNX has a fixed batch size of 1 (as on the Pi).
        action = np.concatenate([sess.run(None, {in_name: o[None]})[0] for o in obs])
        state = step(state, jp.asarray(action))
        frames.append(np.asarray(state.data.qpos))
    return np.stack(frames)


def load_spec(scene_xml: Path) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    # A spec puts the mesh dir ("assets") in front of a height field's file,
    # which the scene already names as "assets/...": keep the bare name.
    for h in spec.hfields:
        if h.file:
            h.file = Path(h.file).name
    return spec


def build_crowd_model(scene_xml: Path, ducks: int, spacing: float):
    """One scene with `ducks` copies of the robot, no contacts (kinematic replay)."""
    def duck_body():
        # A fresh copy of the duck for every attach (a body can be attached once).
        scene = load_spec(scene_xml)
        body = scene.worldbody.first_body()  # the duck's floating base
        while body is not None and body.name in ("", "floor"):
            body = scene.worldbody.next_body(body)
        # The renderer allows at most 1000 materials, and every attached copy
        # brings its own (~29 each). Bake each material's colour into its geoms.
        colours = {m.name: list(m.rgba) for m in scene.materials}
        for g in scene.geoms:
            if g.material:
                g.rgba = colours.get(g.material, list(g.rgba))
                g.material = ""
        return body

    crowd = load_spec(scene_xml)
    # Remove the original duck from the crowd scene; keep floor, lights, sky.
    first = crowd.worldbody.first_body()
    while first is not None:
        nxt = crowd.worldbody.next_body(first)
        if first.name not in ("", "floor"):
            crowd.delete(first)
        first = nxt
    for k in list(crowd.keys):
        crowd.delete(k)

    side = int(np.ceil(np.sqrt(ducks)))
    offsets = []
    for i in range(ducks):
        r, c = divmod(i, side)
        x = (r - (side - 1) / 2) * spacing
        y = (c - (side - 1) / 2) * spacing
        frame = crowd.worldbody.add_frame(pos=[0, 0, 0])
        frame.attach_body(duck_body(), f"d{i}_", "")
        offsets.append((x, y))

    # Drop any material copies the attaches brought along.
    for m in list(crowd.materials):
        if m.name.startswith("d") and "_" in m.name:
            crowd.delete(m)
    crowd.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    crowd.visual.global_.offwidth = 1920
    crowd.visual.global_.offheight = 1080
    model = crowd.compile()
    return model, np.array(offsets)


def label_frame(img: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try:
        big = ImageFont.truetype("DejaVuSans-Bold.ttf", 54)
        small = ImageFont.truetype("DejaVuSans.ttf", 34)
    except OSError:
        big = small = ImageFont.load_default()
    for dx, dy in ((2, 2), (0, 0)):
        fill = (0, 0, 0) if dx else (255, 255, 255)
        d.text((48 + dx, 36 + dy), title, font=big, fill=fill)
        d.text((48 + dx, 106 + dy), subtitle, font=small, fill=fill)
    return np.asarray(im)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--label", default="Learning to walk")
    p.add_argument("--task", default="flat_terrain_backlash")
    p.add_argument("--env", default="joystick", choices=["joystick", *ENV_CLASSES])
    p.add_argument("--ducks", type=int, default=144)
    p.add_argument("--stages", type=int, default=6)
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--spacing", type=float, default=0.45)
    p.add_argument("--command", type=float, nargs=7, default=[0.12, 0, 0, 0, 0, 0, 0])
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames-only", action="store_true")
    p.add_argument("--resumed-from", default="",
                   help="for a run that continued another, e.g. 'walk_m1'")
    args = p.parse_args()

    env = make_env(args.env, args.task)
    schedule = POSTURE_SCHEDULE if args.env == "posture" else None
    steps = int(args.seconds / env.dt)
    ckpts = pick_checkpoints(args.run, args.stages)
    side_n = int(np.ceil(np.sqrt(args.ducks)))
    grid_xy = np.array([((r - (side_n - 1) / 2) * args.spacing, (c - (side_n - 1) / 2) * args.spacing)
                        for r, c in (divmod(i, side_n) for i in range(args.ducks))])
    on_ground = hasattr(env, "ground_z")
    print("Stages:", [s for s, _ in ckpts])

    rollouts = []
    for i, (s, f) in enumerate(ckpts):
        print(f"Rollout {s:,} steps: {f.name}")
        rollouts.append((s, rollout(env, f, args.ducks, steps, args.command, seed=i, schedule=schedule,
                                         self_commanded=args.env in SELF_COMMANDED,
                                         grid=grid_xy if on_ground else None)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.frames_only:
        np.savez_compressed(args.out.with_suffix(".npz"),
                            **{f"s{s}": q for s, q in rollouts})
        print("Saved", args.out.with_suffix(".npz"))
        return

    import mediapy

    model, offsets = build_crowd_model(constants.task_to_xml(args.task), args.ducks, args.spacing)
    if on_ground:
        offsets = np.zeros_like(offsets)  # the ducks already stand on their spots
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.1]
    side = np.ceil(np.sqrt(args.ducks)) * args.spacing
    cam.distance = side * 1.15
    cam.elevation = -28.0

    nq1 = rollouts[0][1].shape[2]
    assert model.nq == nq1 * args.ducks, (model.nq, nq1, args.ducks)
    fps = int(round(1 / env.dt))
    frames = []
    total = sum(len(q) for _, q in rollouts)
    t = 0
    for s, q in rollouts:
        if args.resumed_from:
            sub = f"{args.resumed_from}, then {s / 1e6:.0f} million more steps"
        else:
            sub = "untrained (random policy)" if s == 0 else f"after {s / 1e6:.0f} million steps"
        for k in range(len(q)):
            full = q[k].copy()
            full[:, 0] += offsets[:, 0]
            full[:, 1] += offsets[:, 1]
            data.qpos[:] = full.reshape(-1)[: model.nq]
            mujoco.mj_kinematics(model, data)
            cam.azimuth = 135 + 40 * t / total  # slow orbit across the whole video
            renderer.update_scene(data, cam)
            frames.append(label_frame(renderer.render(), args.label, sub))
            t += 1
        print(f"Rendered stage {s:,}")
    mediapy.write_video(str(args.out), frames, fps=fps)
    print("Wrote", args.out, len(frames), "frames")


if __name__ == "__main__":
    main()
