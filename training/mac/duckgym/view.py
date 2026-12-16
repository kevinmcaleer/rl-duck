"""Watch a policy walk in the MuJoCo viewer, driving it with the keyboard.

On macOS the viewer needs MuJoCo's launcher:  mjpython -m duckgym view <policy>
Keys: arrows = forward/back/left/right, Q/E = turn, space = stop, R = reset.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import EnvConfig
from .env import BatchDuckEnv
from .evaluate import Policy

UP, DOWN, LEFT, RIGHT, SPACE = 265, 264, 263, 262, 32


def view(policy_path: Path, playground: str | None = None, env_cfg: EnvConfig | None = None):
    import mujoco.viewer

    cfg = env_cfg or EnvConfig()
    cfg.noise_level, cfg.action_max_delay = 0.0, 0
    cfg.randomize, cfg.push_enable = False, False
    cfg.episode_length = 10**9
    env = BatchDuckEnv(cfg, 1, playground=playground, threads=1)
    policy = Policy(policy_path)
    obs, _ = env.reset()
    cmd = np.zeros((1, 7))
    state = {"reset": False}

    def key(code):
        step = {UP: (0, 0.05), DOWN: (0, -0.05), LEFT: (1, 0.05), RIGHT: (1, -0.05),
                ord("Q"): (2, 0.25), ord("E"): (2, -0.25)}
        if code in step:
            i, d = step[code]
            cmd[0, i] = np.clip(cmd[0, i] + d, -1.0, 1.0)
        elif code == SPACE:
            cmd[:] = 0
        elif code == ord("R"):
            state["reset"] = True
        print(f"command vx {cmd[0, 0]:+.2f}  vy {cmd[0, 1]:+.2f}  yaw {cmd[0, 2]:+.2f}")

    d, m = env.datas[0], env.models[0]
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
        while v.is_running():
            t = time.time()
            if state["reset"]:
                obs, _ = env.reset()
                d = env.datas[0]
                state["reset"] = False
            env.set_commands(cmd)
            env.info["step"][:] = -(10**9)
            obs, *_ = env.step(policy(obs))
            v.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t)))
    env.close()
