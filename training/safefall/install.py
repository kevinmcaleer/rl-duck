"""Install the safe-fall env into an Open_Duck_Playground clone.

    uv run python training/safefall/install.py /workspace/Open_Duck_Playground

Installs the sit env first (safe fall builds on it), then registers
--env safefall. Safe to run twice.
"""

import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(root: Path) -> None:
    runpy.run_path(str(HERE.parent / "sit" / "install.py"))["main"](root)
    duck = root / "playground" / "open_duck_mini_v2"
    shutil.copy(HERE / "safefall.py", duck / "safefall.py")
    print("  copied safefall.py")
    sit_install = runpy.run_path(str(HERE.parent / "sit" / "install.py"))
    sit_install["register"](duck / "runner.py", "safefall", "SafeFall")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
