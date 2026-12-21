"""The conveyor and the work table: where they are, how fast the belt runs, and how it carries the cup.

Isaac Sim has its own conveyor feature ("surface velocity"), but it does not work when the physics
runs on the GPU: the cup falls through the belt. So our belt is a still block without friction, and
``carry_on_belt`` pushes the cup the way a running belt would: towards the belt's speed, and never
harder than friction could.
"""

from __future__ import annotations

import random

import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase

from simulator.assets.scenes.factory import DARK_STEEL, PLASTIC_GREEN, SAFETY_YELLOW
from simulator.utils.domain_randomization import _episode_rng, _is_explicit_rollout_reset, _rollout_episode_id

# All positions are in metres. The arm stands at x = 9, y = 6 and looks along +y, at the conveyor. The belt runs along +x.
WORK_HEIGHT = 0.90  # the arm, the storage box and the belt are all at this height
BELT_X = (6.5, 11.5)
BELT_Y = 6.50
BELT_WIDTH = 0.46
BELT_TOP = WORK_HEIGHT

CUP_MASS = 0.1
CUP_HEIGHT = 0.0916  # the cup's origin is near its top, this far above whatever it stands on
BELT_FRICTION = 0.5

_STEEL = (0.50, 0.52, 0.54)
_RUBBER = (0.035, 0.035, 0.04)
_LENGTH, _MIDDLE = BELT_X[1] - BELT_X[0], (BELT_X[0] + BELT_X[1]) / 2

CONVEYOR_PARTS: dict[str, dict] = {
    # No friction on the belt: carry_on_belt does that part.
    "belt": {"size": (_LENGTH, BELT_WIDTH, 0.10), "pos": (_MIDDLE, BELT_Y, BELT_TOP - 0.05), "color": _RUBBER, "friction": 0.0},
    "roller_start": {"shape": "cylinder", "size": (0.10, BELT_WIDTH), "pos": (BELT_X[0], BELT_Y, BELT_TOP - 0.05), "color": _RUBBER},
    "roller_end": {"shape": "cylinder", "size": (0.10, BELT_WIDTH), "pos": (BELT_X[1], BELT_Y, BELT_TOP - 0.05), "color": _RUBBER},
    "motor": {"size": (0.45, 0.28, 0.28), "pos": (BELT_X[1] - 0.6, BELT_Y, 0.62), "color": PLASTIC_GREEN},
}
for _name, _side in (("near", -1), ("far", 1)):  # the side of the arm, and the other side
    _y = BELT_Y + _side * (BELT_WIDTH / 2 + 0.015)
    CONVEYOR_PARTS[f"side_{_name}"] = {"size": (_LENGTH + 0.16, 0.03, 0.16), "pos": (_MIDDLE, _y, BELT_TOP - 0.06), "color": _STEEL}
    CONVEYOR_PARTS[f"stripe_{_name}"] = {"size": (_LENGTH + 0.16, 0.034, 0.03), "pos": (_MIDDLE, _y, BELT_TOP - 0.06), "color": SAFETY_YELLOW, "solid": False}
    for _i in range(5):
        _x = BELT_X[0] + 0.25 + _i * (_LENGTH - 0.5) / 4
        CONVEYOR_PARTS[f"leg_{_name}_{_i}"] = {"size": (0.06, 0.05, BELT_TOP - 0.14), "pos": (_x, _y, (BELT_TOP - 0.14) / 2), "color": DARK_STEEL}
        CONVEYOR_PARTS[f"foot_{_name}_{_i}"] = {"size": (0.14, 0.12, 0.02), "pos": (_x, _y, 0.01), "color": DARK_STEEL}

# The table ends 1 cm before the conveyor. Only the arm and the storage box stand on it.
_TABLE_X, _TABLE_Y = (8.25, 9.45), (5.60, 6.23)
TABLE_PARTS: dict[str, dict] = {
    "top": {
        "size": (_TABLE_X[1] - _TABLE_X[0], _TABLE_Y[1] - _TABLE_Y[0], 0.05),
        "pos": (sum(_TABLE_X) / 2, sum(_TABLE_Y) / 2, WORK_HEIGHT - 0.025), "color": (0.42, 0.44, 0.45),
    },
    "shelf": {
        "size": (_TABLE_X[1] - _TABLE_X[0] - 0.1, _TABLE_Y[1] - _TABLE_Y[0] - 0.1, 0.03),
        "pos": (sum(_TABLE_X) / 2, sum(_TABLE_Y) / 2, 0.25), "color": DARK_STEEL,
    },
}
for _i, (_x, _y) in enumerate((x, y) for x in _TABLE_X for y in _TABLE_Y):
    _inwards = (0.04 if _x == _TABLE_X[0] else -0.04, 0.04 if _y == _TABLE_Y[0] else -0.04)
    TABLE_PARTS[f"leg_{_i}"] = {"size": (0.07, 0.07, WORK_HEIGHT - 0.05), "pos": (_x + _inwards[0], _y + _inwards[1], (WORK_HEIGHT - 0.05) / 2), "color": DARK_STEEL}


class set_belt_speed(ManagerTermBase):
    """Reset event: draw the episode's belt speed. The cup starts at that speed, as if it was already riding.

    Tests (``scripts/rollout.py``) number their episodes. There the speed depends only on the seed and the
    episode number, so every model is tested on the same speeds.
    """

    def __init__(self, cfg: EventTerm, env):
        super().__init__(cfg, env)
        self._rng = random.Random(f"{env.cfg.seed or 0}:belt_speed")
        env.belt_speed = torch.zeros(env.num_envs, device=env.device)

    def __call__(self, env, env_ids, speed_range: tuple[float, float], cup_name: str = "blue_cup"):
        for env_id in env_ids.tolist():
            episode_id = _rollout_episode_id(env, env_id)
            if episode_id is None:
                env.belt_speed[env_id] = self._rng.uniform(*speed_range)
            elif _is_explicit_rollout_reset(env):
                env.belt_speed[env_id] = _episode_rng(env, "belt_speed", episode_id).uniform(*speed_range)
            # otherwise a robot finished early and was reset in the middle of a test round: keep its speed

        velocity = torch.zeros(len(env_ids), 6, device=env.device)
        velocity[:, 0] = env.belt_speed[env_ids]
        env.scene[cup_name].write_root_velocity_to_sim(velocity, env_ids=env_ids)


def carry_on_belt(env, env_ids, cup_name: str = "blue_cup") -> None:
    """Runs after every simulation step: push the cup along while it stands on the belt."""
    cup = env.scene[cup_name]
    x, y, z = (cup.data.root_pos_w - env.scene.env_origins).unbind(dim=1)
    on_belt = (x > BELT_X[0]) & (x < BELT_X[1]) & ((y - BELT_Y).abs() < BELT_WIDTH / 2)
    on_belt &= (z > BELT_TOP) & (z < BELT_TOP + CUP_HEIGHT + 0.005)

    # How much slower than the belt the cup moves. The push halves this in every step...
    slip = -cup.data.root_com_lin_vel_w[:, :2]
    slip[:, 0] += env.belt_speed
    push = CUP_MASS * slip / (2 * env.physics_dt)
    # ...but friction can only push so hard.
    strongest = BELT_FRICTION * CUP_MASS * 9.81
    push *= (strongest / push.norm(dim=1, keepdim=True).clamp_min(1e-6)).clamp(max=1.0)

    force = torch.zeros(env.num_envs, 1, 3, device=env.device)
    force[:, 0, :2] = push * on_belt.unsqueeze(1)
    cup.permanent_wrench_composer.set_forces_and_torques(force, torch.zeros_like(force), is_global=True)


def belt_speed(env) -> torch.Tensor:
    """Observation, shape (num_envs, 1): the belt's speed in m/s, like the reading of a real belt's speed sensor."""
    speed = getattr(env, "belt_speed", None)  # not there yet while the environment is being built
    return torch.zeros(env.num_envs, 1, device=env.device) if speed is None else speed.unsqueeze(1).clone()
