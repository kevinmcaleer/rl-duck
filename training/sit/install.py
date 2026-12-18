"""Install the sit env into an Open_Duck_Playground clone.

    python training/sit/install.py /workspace/Open_Duck_Playground

Needs the posture env (training/posture/install.py) and builds the
body-collision model (training/common/body_collision.py). Registers
--env sit, and lets an env set its own PPO episode length through
`ppo_episode_length` in its config. Safe to run twice.
"""

import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def register(runner: Path, name: str, cls: str) -> None:
    text = runner.read_text()
    if f'"{name}"' in text:
        print(f"  runner already knows {name}")
        return
    anchor = '            "posture": (posture, posture.Posture),\n'
    imp = "from playground.open_duck_mini_v2 import joystick, posture, standing\n"
    if text.count(anchor) != 1 or text.count(imp) != 1:
        sys.exit(f"Install the posture env first: can't register {name} in {runner}")
    text = text.replace(anchor, anchor + f'            "{name}": ({name}, {name}.{cls}),\n')
    text = text.replace(imp, imp + f"from playground.open_duck_mini_v2 import {name}\n")
    runner.write_text(text)
    print(f"  registered --env {name} in runner.py")


def patch_episode_length(root: Path) -> None:
    common = root / "playground" / "common" / "runner.py"
    text = common.read_text()
    if "ppo_episode_length" in text:
        return
    old = '        )  # TODO\n        self.ppo_training_params = dict(self.ppo_params)\n'
    if text.count(old) != 1:
        sys.exit(f"Upstream changed: can't patch episode length in {common}")
    new = (
        '        )  # TODO\n'
        '        if self.env_config is not None and "ppo_episode_length" in self.env_config:\n'
        '            self.ppo_params.episode_length = self.env_config.ppo_episode_length\n'
        '        self.ppo_training_params = dict(self.ppo_params)\n'
    )
    common.write_text(text.replace(old, new))
    print("  runner takes ppo_episode_length from the env config")


def main(root: Path) -> None:
    runpy.run_path(str(HERE.parent / "common" / "body_collision.py"))["main"](root)
    duck = root / "playground" / "open_duck_mini_v2"
    shutil.copy(HERE / "sit.py", duck / "sit.py")
    print("  copied sit.py")
    register(duck / "runner.py", "sit", "Sit")
    patch_episode_length(root)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
