"""The arithmetic of catching a moving cup: where the hand has to be, when, and how fast.

The belt moves at a steady speed, so the cup's place in the future is known:

    cup(T) = cup(now) + belt speed * (T - now)

The hand has to be at that place at time T *with the same speed as the cup*. Seen from the hand, the cup then
stands still, and it can be grasped like a cup on a table. Every part of the motion is a smooth curve with a
chosen position and speed at both ends. The hand has finished braking when it gets there: the arm is heavy, and
if it still had to brake at the grasp, it would shoot 8 mm past the cup.

Only needs torch, so it can be tested without the simulator. Positions in m, times in s, speeds in m/s.
"""

from __future__ import annotations

import torch

# How long each part of the motion takes.
REACH = 2.8  # from the start pose to above the place where the cup will be
DESCEND = 1.0  # down to the cup, moving along with it
CLOSE = 0.4  # close the fingers, still moving along
LIFT = 0.8
CARRY = 3.0  # to above the box
LOWER = 0.7
OPEN = 0.3
RETREAT = 0.8

# The moments between the parts: TIMES[0] is the start, TIMES[2] is when the fingers start to close.
TIMES = [0.0]
for _part in (REACH, DESCEND, CLOSE, LIFT, CARRY, LOWER, OPEN, RETREAT):
    TIMES.append(TIMES[-1] + _part)
GRASP_TIME, HELD_TIME, RELEASE_TIME, END_TIME = TIMES[2], TIMES[3], TIMES[6], TIMES[8]

# Height of the hand above the cup's origin (the cup's origin is near its top; fingertips are 11 cm below the hand).
HOVER_ABOVE_CUP = 0.155
GRASP_ABOVE_CUP = 0.075
LIFT_HEIGHT = 0.14
# Height of the hand above the bottom of the box.
CARRY_ABOVE_BOX = 0.345
RELEASE_ABOVE_BOX = 0.21


def _up(height: float, like: torch.Tensor) -> torch.Tensor:
    return torch.tensor([0.0, 0.0, height], device=like.device, dtype=like.dtype)


def plan_catch(now: float, cup, belt_velocity, hand_start, box) -> tuple[torch.Tensor, torch.Tensor]:
    """Position and speed of the hand at every moment in ``TIMES``.

    Args:
        now: Time since the start of the episode.
        cup: Where the cup is now, shape (n, 3).
        belt_velocity: (n, 3).
        hand_start: Where the hand was at time 0, (n, 3).
        box: The storage box, (n, 3).

    Returns:
        points, speeds: both (n, len(TIMES), 3).
    """

    def cup_at(time):
        return cup + belt_velocity * (time - now)

    above_cup = cup_at(TIMES[1]) + _up(HOVER_ABOVE_CUP, cup)
    at_cup = cup_at(GRASP_TIME) + _up(GRASP_ABOVE_CUP, cup)
    held = cup_at(HELD_TIME) + _up(GRASP_ABOVE_CUP, cup)
    lifted = held + belt_velocity * LIFT / 2 + _up(LIFT_HEIGHT, cup)  # slows down while it goes up
    above_box = box + _up(CARRY_ABOVE_BOX, cup)
    in_box = box + _up(RELEASE_ABOVE_BOX, cup)

    still = torch.zeros_like(cup)
    points = [hand_start, above_cup, at_cup, held, lifted, above_box, in_box, in_box, above_box]
    speeds = [still, belt_velocity, belt_velocity, belt_velocity, still, still, still, still, still]
    return torch.stack(points, dim=1), torch.stack(speeds, dim=1)


def hand_at(time: float, points: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
    """Where the hand should be at ``time``: a smooth curve (quintic Hermite) through the plan."""
    time = min(max(time, 0.0), END_TIME)
    part = next(i for i in range(len(TIMES) - 1) if time <= TIMES[i + 1])
    length = TIMES[part + 1] - TIMES[part]
    s = (time - TIMES[part]) / length
    return (
        (1 - 10 * s**3 + 15 * s**4 - 6 * s**5) * points[:, part]
        + (s - 6 * s**3 + 8 * s**4 - 3 * s**5) * length * speeds[:, part]
        + (10 * s**3 - 15 * s**4 + 6 * s**5) * points[:, part + 1]
        + (-4 * s**3 + 7 * s**4 - 3 * s**5) * length * speeds[:, part + 1]
    )


def top_speed(points: torch.Tensor, speeds: torch.Tensor, start: float, end: float) -> torch.Tensor:
    """The highest speed the hand needs between ``start`` and ``end``, shape (n,)."""
    dt = 0.02
    times = [start + dt * i for i in range(int((end - start) / dt) + 1)]
    path = torch.stack([hand_at(t, points, speeds) for t in times])
    return (path.diff(dim=0).norm(dim=-1) / dt).max(dim=0).values
