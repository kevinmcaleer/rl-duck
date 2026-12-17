"""Install the express env into an Open_Duck_Playground clone.

    uv run python training/stand/install.py /workspace/Open_Duck_Playground

Installs the posture env first, then registers --env express. Safe to run twice.
"""

import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(root: Path) -> None:
    runpy.run_path(str(HERE.parent / "posture" / "install.py"))["main"](root)
    # posture.py changes over time: always copy the current one.
    duck = root / "playground" / "open_duck_mini_v2"
    shutil.copy(HERE.parent / "posture" / "posture.py", duck / "posture.py")
    shutil.copy(HERE / "express.py", duck / "express.py")
    print("  copied express.py")
    sit_install = runpy.run_path(str(HERE.parent / "sit" / "install.py"))
    sit_install["register"](duck / "runner.py", "express", "Express")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
