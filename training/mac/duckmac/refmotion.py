"""Polynomial reference walk (the Playground's PolyReferenceMotion), batched in NumPy."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


class PolyReferenceMotion:
    def __init__(self, pkl: str | Path):
        with open(pkl, "rb") as f:
            data = pickle.load(f)
        entries = {}
        first = None
        for name, item in data.items():
            dx, dy, dth = (float(v) for v in name.split("_")[:3])
            # np.polyval wants the highest power first; the pickle stores it last
            entries[(dx, dy, dth)] = np.stack(
                [np.flip(np.asarray(c, dtype=np.float64)) for c in item["coefficients"].values()]
            )
            first = first or item
        self.period = first["period"]
        self.fps = first["fps"]
        self.nb_steps_in_period = int(self.period * self.fps)
        self.dxs = np.array(sorted({k[0] for k in entries}))
        self.dys = np.array(sorted({k[1] for k in entries}))
        self.dthetas = np.array(sorted({k[2] for k in entries}))
        self.coeffs = np.stack(
            [np.stack([np.stack([entries[(x, y, t)] for t in self.dthetas]) for y in self.dys])
             for x in self.dxs]
        )  # (nx, ny, nth, dims, degree + 1)
        self.dims = self.coeffs.shape[3]
        # The Playground clips to [min(0, lowest), max(0, highest)]
        self._ranges = [
            (min(0.0, v.min()), max(0.0, v.max())) for v in (self.dxs, self.dys, self.dthetas)
        ]

    def _index(self, values: np.ndarray, grid: np.ndarray, rng: tuple) -> np.ndarray:
        v = np.clip(values, *rng)
        return np.argmin(np.abs(grid[None, :] - v[:, None]), axis=1)

    def get(self, cmd: np.ndarray, i: np.ndarray) -> np.ndarray:
        """Reference frames (n, dims) for commands (n, >=3) at gait steps i (n,)."""
        ix = self._index(cmd[:, 0], self.dxs, self._ranges[0])
        iy = self._index(cmd[:, 1], self.dys, self._ranges[1])
        it = self._index(cmd[:, 2], self.dthetas, self._ranges[2])
        c = self.coeffs[ix, iy, it]  # (n, dims, K)
        t = np.clip((i % self.nb_steps_in_period) / self.nb_steps_in_period, 0.0, 1.0)
        out = np.zeros(c.shape[:2])
        for k in range(c.shape[2]):  # Horner
            out = out * t[:, None] + c[:, :, k]
        return out
