"""Bigger-step walk for Open Duck Mini V2: longer, slower, higher steps.

The upstream walk imitates reference motions with quick, short steps
(0.18 s on each foot, 4 cm foot lift, at most 6 cm per step), which on the
real duck looks like a shuffle. training/bigstep/make_refs.sh makes a new set
of reference motions with 0.24 s on each foot, a shorter double-support
phase, 5.5 cm lift and up to 10 cm per step, and this env imitates those.

Everything else is the walk (joystick env, with the rl-duck M1 and M6
changes). The forward speed range goes up to 0.2 m/s (was 0.15).

Action scale is 0.5 rad (the walk uses 0.25). With 0.25 the policy can move
each joint at most 0.25 rad from home, but the upstream reference already
swings the knee through 0.75 rad and these bigger steps through 1.15 rad:
the first bigger-step run (0.25) gave up on the reference and shuffled with
3.6 cm strides. The runtime must use -a 0.5 with this walk.

The Pi runtime must use the same reference file (polynomial_coefficients_bigstep.pkl):
its gait phase period comes from it.
"""

from typing import Any, Dict, Optional, Union

from ml_collections import config_dict

from playground.common.poly_reference_motion import PolyReferenceMotion

from . import joystick

REF = "playground/open_duck_mini_v2/data/polynomial_coefficients_bigstep.pkl"


def default_config() -> config_dict.ConfigDict:
    cfg = joystick.default_config()
    cfg.lin_vel_x = [-0.12, 0.2]
    cfg.action_scale = 0.5
    return cfg


class BigStep(joystick.Joystick):
    def __init__(
        self,
        task: str = "flat_terrain_backlash",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(task=task, config=config, config_overrides=config_overrides)

    def _post_init(self) -> None:
        super()._post_init()
        self.PRM = PolyReferenceMotion(REF)
