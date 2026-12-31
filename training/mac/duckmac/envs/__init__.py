"""The duck tasks, by the names the RunPod runner uses (--env)."""

from .posture import Posture
from .recover import GentleGetUp, GetUp, Rollover, SafeFall, Sit
from .tricks import Express, Jump, LookAt, OneLeg, PushStand
from .walk import BigStep, RoughWalk, Walk, WalkM6

ENVS = {
    cls.name: cls
    for cls in (Walk, WalkM6, RoughWalk, BigStep, Posture, PushStand, Sit, GetUp, GentleGetUp, Rollover,
                SafeFall, Express, LookAt, OneLeg, Jump)
}


def make(name: str):
    try:
        return ENVS[name]
    except KeyError:
        raise SystemExit(f"Unknown env {name!r}. Available: {', '.join(sorted(ENVS))}") from None
