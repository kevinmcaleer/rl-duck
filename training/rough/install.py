"""Install the rough-ground walk into an Open_Duck_Playground clone.

    uv run python training/rough/install.py /workspace/Open_Duck_Playground

Makes the rough ground first, then registers
--env rough (task rough_terrain_duck). Safe to run twice.
"""

import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def patch_num_envs(root: Path) -> None:
    common = root / "playground" / "common" / "runner.py"
    text = common.read_text()
    if "ppo_num_envs" in text:
        return
    old = "        self.ppo_training_params = dict(self.ppo_params)\n"
    if text.count(old) != 1:
        sys.exit(f"Upstream changed: can't patch num_envs in {common}")
    new = (
        '        if self.env_config is not None and "ppo_num_envs" in self.env_config:\n'
        "            self.ppo_params.num_envs = self.env_config.ppo_num_envs\n" + old
    )
    common.write_text(text.replace(old, new))
    print("  runner takes ppo_num_envs from the env config")


def main(root: Path) -> None:
    runpy.run_path(str(HERE / "make_terrain.py"))["main"](root)
    duck = root / "playground" / "open_duck_mini_v2"
    shutil.copy(HERE / "rough.py", duck / "rough.py")
    print("  copied rough.py")
    sit_install = runpy.run_path(str(HERE.parent / "sit" / "install.py"))
    sit_install["register"](duck / "runner.py", "rough", "RoughWalk")
    patch_num_envs(root)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
