"""Watch a policy in the MuJoCo viewer.

    uv run mjpython -m duckmac.play --env walk checkpoints/walk_mac1/<newest>.onnx --command 0.1 0 0 0 0 0 0
    uv run mjpython -m duckmac.play --env getup getup.onnx

On macOS the viewer needs mjpython (it comes with MuJoCo) instead of python.
One duck, the policy's mean action (as on the Pi), no observation noise.
--command fixes the 7 command numbers; without it the env draws them as in
training. The duck starts again when it falls or the episode ends.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from . import envs
from .networks import ActorCritic
from .onnx_io import import_onnx


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy", help="an .onnx policy")
    p.add_argument("--env", default="walk")
    p.add_argument("--command", nargs=7, type=float)
    p.add_argument("--playground")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = p.parse_args(argv)
    cls = envs.make(a.env)
    cfg = cls.default_config().override(a.set)
    cfg.noise.level = 0.0
    cfg.randomize.enable = False
    env = cls(1, cfg, playground=a.playground, seed=int(time.time()))
    obs, priv = env.observe_all()
    net = ActorCritic(obs.shape[1], priv.shape[1], env.action_size)
    import_onnx(a.policy, net)
    view = mujoco.MjData(env.model)

    def fix_command():
        if a.command is not None:
            env.command[:] = a.command
            obs[:, 6:13] = a.command

    fix_command()
    with mujoco.viewer.launch_passive(env.model, view) as viewer:
        while viewer.is_running():
            t0 = time.time()
            with torch.no_grad():
                act = net.deterministic(torch.from_numpy(obs)).numpy()
            obs, _, _, done, _, _ = env.step(act)
            if done[0]:
                fix_command()
            elif a.command is not None:
                env.command[:] = a.command
            view.qpos[:] = env.qpos[0]
            view.qvel[:] = env.qvel[0]
            mujoco.mj_forward(env.model, view)
            viewer.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
