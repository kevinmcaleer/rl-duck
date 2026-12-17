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


def main(root: Path) -> None:
    runpy.run_path(str(HERE / "make_terrain.py"))["main"](root)
    duck = root / "playground" / "open_duck_mini_v2"
    shutil.copy(HERE / "rough.py", duck / "rough.py")
    print("  copied rough.py")
    sit_install = runpy.run_path(str(HERE.parent / "sit" / "install.py"))
    sit_install["register"](duck / "runner.py", "rough", "RoughWalk")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
