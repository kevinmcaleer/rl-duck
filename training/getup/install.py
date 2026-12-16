"""Install the get-up env into an Open_Duck_Playground clone.

    uv run python training/getup/install.py /workspace/Open_Duck_Playground

Installs the sit env first (the get-up env builds on it), then registers
--env getup. Safe to run twice.
"""

import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(root: Path) -> None:
    sit_install = runpy.run_path(str(HERE.parent / "sit" / "install.py"))
    sit_install["main"](root)
    duck = root / "playground" / "open_duck_mini_v2"
    shutil.copy(HERE / "getup.py", duck / "getup.py")
    print("  copied getup.py")
    sit_install["register"](duck / "runner.py", "getup", "GetUp")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
