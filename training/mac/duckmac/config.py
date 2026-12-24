"""Nested config with attribute access and command-line overrides (key.sub=value)."""

from __future__ import annotations

import ast
import copy
from typing import Any


class Config(dict):
    def __getattr__(self, k: str) -> Any:
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k: str, v: Any) -> None:
        self[k] = v

    @staticmethod
    def make(d: dict) -> "Config":
        return Config({k: Config.make(v) if isinstance(v, dict) else v for k, v in d.items()})

    def copy(self) -> "Config":
        return Config.make(copy.deepcopy(dict(self)))

    def override(self, items: list[str] | None) -> "Config":
        """Apply ["reward_scales.alive=10", "push.enable=False", ...]."""
        for item in items or []:
            key, _, text = item.partition("=")
            try:
                value = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                value = text
            node = self
            parts = key.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, Config())
            if parts[-1] not in node:
                print(f"  note: {key} is a new setting")
            node[parts[-1]] = value
        return self
