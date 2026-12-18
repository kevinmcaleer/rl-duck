"""Make the rough-ground scene for the walk: bumps, slopes and small steps.

    uv run python training/rough/make_terrain.py /workspace/Open_Duck_Playground

Writes xmls/assets/hfield_duck.png and xmls/scene_rough_terrain_duck.xml (the
backlash duck on that ground) and registers the task "rough_terrain_duck".

The ground is 16 x 16 m, cut into 4 m squares. Each square is one of:
  flat     - as before
  bumps    - lumpy floor, 0.5-1.5 cm high, 10-30 cm apart
  slope    - ramps up and down, 3-8 degrees
  steps    - mats and rug edges, 0.5-1.5 cm high
  mixed    - bumps on a slope
The upstream rough scene is 1 cm noise only. Safe to run twice.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 8.0  # half width, m
PIXELS = 256  # 6.3 cm per pixel (512 ran the GPU out of memory)
Z_MAX = 0.12  # m for a white pixel
TASK = "rough_terrain_duck"


def make_heights(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = PIXELS
    res = 2 * SIZE / (n - 1)
    h = np.zeros((n, n))
    cells = 4
    px = n // cells
    kinds = ["flat", "bumps", "slope", "steps", "mixed"]
    for i in range(cells):
        for j in range(cells):
            kind = kinds[rng.integers(len(kinds))]
            ys, xs = np.mgrid[0:px, 0:px] * res
            patch = np.zeros((px, px))
            if kind in ("slope", "mixed"):
                grade = np.tan(np.deg2rad(rng.uniform(3, 8)))
                period = rng.uniform(1.0, 2.5)
                ang = rng.uniform(0, np.pi)
                s = xs * np.cos(ang) + ys * np.sin(ang)
                tri = np.abs((s / period) % 2 - 1)  # 0..1 triangle wave
                patch += tri * period * grade
            if kind in ("bumps", "mixed"):
                amp = rng.uniform(0.005, 0.015)
                for _ in range(6):
                    lam = rng.uniform(0.1, 0.3)
                    a, b = rng.uniform(0, 2 * np.pi, 2)
                    d = rng.uniform(0, np.pi)
                    patch += amp / 6 * np.sin(2 * np.pi * (xs * np.cos(d) + ys * np.sin(d)) / lam + a) * np.cos(b)
                patch += amp / 2
            if kind == "steps":
                for _ in range(rng.integers(6, 14)):
                    w, l = rng.integers(int(0.2 / res), int(0.8 / res), 2)
                    r0, c0 = rng.integers(0, px - 1, 2)
                    patch[r0 : r0 + w, c0 : c0 + l] += rng.uniform(0.005, 0.015)
            h[i * px : (i + 1) * px, j * px : (j + 1) * px] = patch
    # Keep a flat pad in the middle, where the render and evals start.
    c = n // 2
    pad = int(0.5 / res)
    h[c - pad : c + pad, c - pad : c + pad] = 0.0
    return np.clip(h, 0.0, Z_MAX)


def main(root: Path) -> None:
    duck = root / "playground" / "open_duck_mini_v2"
    xmls = duck / "xmls"
    h = make_heights()
    img = np.round(h / Z_MAX * 255).astype(np.uint8)
    Image.fromarray(img, mode="L").save(xmls / "assets" / "hfield_duck.png")
    print(f"  wrote hfield_duck.png, highest point {h.max() * 100:.1f} cm")

    scene = (xmls / "scene_rough_terrain_backlash.xml").read_text()
    old = '<hfield name="hfield" file="assets/hfield.png" size="10 10 .01 0.1"/>'
    assert old in scene, "Upstream changed: can't make the rough scene"
    scene = scene.replace(
        old, f'<hfield name="hfield" file="assets/hfield_duck.png" size="{SIZE} {SIZE} {Z_MAX} 0.1"/>'
    )
    (xmls / f"scene_{TASK}.xml").write_text(scene)
    print(f"  wrote scene_{TASK}.xml")

    const = duck / "constants.py"
    c = const.read_text()
    if TASK not in c:
        anchor = '        "rough_terrain_backlash": ROUGH_TERRAIN_BACKLASH_XML,\n'
        assert anchor in c, "Upstream changed: can't register the task in constants.py"
        c = c.replace(anchor, anchor + f'        "{TASK}": ROOT_PATH / "xmls" / "scene_{TASK}.xml",\n')
        const.write_text(c)
        print(f"  registered task {TASK}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
