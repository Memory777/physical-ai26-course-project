"""The plan for catching the cup, without the simulator."""

import importlib.util
from pathlib import Path

import pytest
import torch

# Loaded from its file, because the simulator package is not installed in the training environment.
_path = Path(__file__).resolve().parents[1] / "packages/simulator/src/simulator/utils/catch_plan.py"
_spec = importlib.util.spec_from_file_location("catch_plan", _path)
catch_plan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(catch_plan)
END_TIME, GRASP_TIME, HELD_TIME, RELEASE_TIME, TIMES = (
    getattr(catch_plan, name) for name in ("END_TIME", "GRASP_TIME", "HELD_TIME", "RELEASE_TIME", "TIMES")
)
hand_at, plan_catch, top_speed = catch_plan.hand_at, catch_plan.plan_catch, catch_plan.top_speed

HAND = torch.tensor([[9.0, 6.307, 1.49]])
BOX = torch.tensor([[8.62, 6.115, 0.901]])


def plan(speed, start_x=8.725, now=0.0):
    cup = torch.tensor([[start_x + speed * now, 6.5, 0.9916]])
    belt = torch.tensor([[speed, 0.0, 0.0]])
    return plan_catch(now, cup, belt, HAND, BOX)


@pytest.mark.parametrize("speed", [0.0, 0.03, 0.05, 0.08])
def test_hand_rides_along_with_the_cup_while_the_fingers_close(speed):
    points, speeds = plan(speed)
    for time in torch.linspace(GRASP_TIME, HELD_TIME, 9).tolist():
        cup_x = 8.725 + speed * time
        hand = hand_at(time, points, speeds)[0]
        assert hand[0].item() == pytest.approx(cup_x, abs=1e-4)
        assert hand[1].item() == pytest.approx(6.5, abs=1e-4)


def test_hand_arrives_with_the_speed_of_the_cup():
    points, speeds = plan(0.08)
    dt = 0.01
    velocity = (hand_at(GRASP_TIME, points, speeds) - hand_at(GRASP_TIME - dt, points, speeds)) / dt
    assert velocity[0, 0].item() == pytest.approx(0.08, abs=2e-3)
    assert abs(velocity[0, 2].item()) < 2e-2  # and is no longer going down


def test_the_path_has_no_jumps():
    points, speeds = plan(0.05)
    path = torch.stack([hand_at(i / 60, points, speeds)[0] for i in range(int(END_TIME * 60) + 1)])
    assert path.diff(dim=0).norm(dim=1).max().item() < 0.01  # less than 1 cm per step


def test_planning_again_later_gives_the_same_meeting_place():
    early, _ = plan(0.06, now=0.0)
    late, _ = plan(0.06, now=2.0)
    assert torch.allclose(early, late, atol=1e-4)


def test_the_hand_never_has_to_go_faster_than_45_cm_per_s():
    for speed in (0.025, 0.085):  # the slowest and fastest belt we record
        for start_x in (8.65, 8.80):
            points, speeds = plan(speed, start_x)
            assert top_speed(points, speeds, 0.0, END_TIME).item() < 0.45


def test_parts_are_in_order():
    assert TIMES == sorted(TIMES) and GRASP_TIME < HELD_TIME < RELEASE_TIME < END_TIME
