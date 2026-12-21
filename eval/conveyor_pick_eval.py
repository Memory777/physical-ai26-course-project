"""Test of the conveyor-pick task: the same cups, belt speeds and lights for every model (seed 42).

    python scripts/rollout.py --task=eval/conveyor_pick_eval.py ...

The scene and the success check are those of the task. Only the ranges below belong to the test. They are a little
smaller than what we record (``conveyor_pick_env_cfg.py``), so that the test has no cases right at the edge of the data.
"""

import gymnasium as gym
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from leisaac.utils.domain_randomization import domain_randomization
from simulator.tasks.conveyor_pick.conveyor import set_belt_speed
from simulator.tasks.conveyor_pick.conveyor_pick_env_cfg import ConveyorPickEnvCfg
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)


@configclass
class ConveyorPickEvalEnvCfg(ConveyorPickEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 20
        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(
                    pose_ranges={"blue_cup": {"x": (-0.065, 0.065), "y": (-0.015, 0.015), "z": (0.0, 0.0)}},
                    min_distance=0.0,
                ),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=(2500.0, 8000.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(3000.0, 6500.0),
                ),
                choose_object_reference_forms(self.reference_weights),
                EventTerm(func=set_belt_speed, mode="reset", params={"speed_range": (0.03, 0.08)}),
            ],
        )


TASK_ID = "Team-ConveyorPick-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ConveyorPickEvalEnvCfg"},
)
