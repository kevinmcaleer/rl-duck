"""Bigger-step walk for Open Duck Mini V2: longer, slower, higher steps.

The upstream walk imitates reference motions with quick, short steps
(0.18 s on each foot, 4 cm foot lift, at most 6 cm per step), which on the
real duck looks like a shuffle. training/bigstep/make_refs.sh makes a new set
of reference motions with 0.24 s on each foot, a shorter double-support
phase, 5.5 cm lift and up to 10 cm per step, and this env imitates those.

Everything else is the walk (joystick env, with the rl-duck M1 and M6
changes). The forward speed range goes up to 0.2 m/s (was 0.15).

Third try (walk_m12c): two rewards that pay directly for big steps, because
the policy ignored the reference when imitation was the only thing asking
for them (imitation is weighted 1 against alive 20):
- feet_air_time: when a foot lands, how long it was in the air beyond 0.15 s
  (capped at 0.45 s). Pays only when the duck is told to move.
- feet_clearance: when a foot lands, how high it got during that swing,
  above its standing height, up to 5 cm.
Both pay once per step at touchdown, so standing on one leg earns nothing.
A touchdown after less than 0.15 s in the air costs (the air-time term goes
negative) and earns no lift reward: walk_m12c (where every touchdown earned
a little lift reward, because the standing foot height was measured 1 cm low)
learned to chatter its feet at 9 steps/s. Lift is now measured from the
foot's own height at touchdown.
Imitation is raised to 3. This run continues walk_m6b (a stable walk) at
action scale 0.25, so the runtime needs no -a change.

History: walk_m12/m12b used action scale 0.25/0.5. With 0.25 the policy can move
each joint at most 0.25 rad from home, but the upstream reference already
swings the knee through 0.75 rad and these bigger steps through 1.15 rad:
the first bigger-step run (0.25) gave up on the reference and shuffled with
3.6 cm strides. The runtime must use -a 0.5 with this walk.

The Pi runtime must use the same reference file (polynomial_coefficients_bigstep.pkl):
its gait phase period comes from it.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx

from playground.common.poly_reference_motion import PolyReferenceMotion

from . import joystick

REF = "playground/open_duck_mini_v2/data/polynomial_coefficients_bigstep.pkl"


def default_config() -> config_dict.ConfigDict:
    cfg = joystick.default_config()
    cfg.lin_vel_x = [-0.12, 0.2]
    cfg.action_scale = 0.25
    cfg.reward_config.scales.imitation = 3.0
    cfg.reward_config.scales.feet_air_time = 60.0
    cfg.reward_config.scales.feet_clearance = 20.0
    cfg.air_time_min = 0.15
    cfg.air_time_max = 0.45
    cfg.clearance_target = 0.05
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
        d = mujoco.MjData(self._mj_model)
        d.qpos[:] = self._mj_model.keyframe("home").qpos
        mujoco.mj_forward(self._mj_model, d)
        self._stance_z = jp.array(d.site_xpos[self._feet_site_id][:, 2])

    def _get_reward(self, data: mjx.Data, action: jax.Array, info: dict[str, Any],
                    metrics: dict[str, Any], done: jax.Array, first_contact: jax.Array,
                    contact: jax.Array) -> dict[str, jax.Array]:
        ret = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        cfg = self._config
        moving = jp.linalg.norm(info["command"][:3]) > 0.01
        # step() adds dt to feet_air_time before the reward and zeroes it after.
        air_time = info["feet_air_time"]
        air = jp.clip(air_time - cfg.air_time_min, -cfg.air_time_min,
                      cfg.air_time_max - cfg.air_time_min)
        ret["feet_air_time"] = jp.sum(air * first_contact) * moving
        foot_z = data.site_xpos[self._feet_site_id][:, 2]
        lift = jp.clip((info["swing_peak"] - foot_z) / cfg.clearance_target, 0.0, 1.0)
        long_step = air_time >= cfg.air_time_min
        ret["feet_clearance"] = jp.sum(lift * first_contact * long_step) * moving
        return ret
