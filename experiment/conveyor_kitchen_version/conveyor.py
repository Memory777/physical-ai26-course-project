"""The conveyor belt: where it is, how fast it runs, and how it carries the cup.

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

from simulator.utils.domain_randomization import _episode_rng, _is_explicit_rollout_reset, _rollout_episode_id

# All positions are in metres, in the kitchen's own coordinates. The belt runs along +x, away from the front camera.
COUNTER_TOP = 0.875
BELT_X = (8.40, 9.50)
BELT_Y = 6.50
BELT_WIDTH = 0.14
BELT_TOP = COUNTER_TOP + 0.04

CUP_MASS = 0.1
CUP_HEIGHT = 0.0916  # the cup's origin is near its top, this far above whatever it stands on
BELT_FRICTION = 0.5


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
