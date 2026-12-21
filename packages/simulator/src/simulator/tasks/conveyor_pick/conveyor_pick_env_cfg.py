"""Conveyor pick: catch the blue cup while a conveyor belt carries it past, and put it in the storage box.

The arm and the cup come from the cup-stacking task, the box comes from the toy-blocks task. New are the factory
(``assets/scenes/factory.py``), the conveyor and the table (``conveyor.py``), the belt's speed as an input of the
policy, the place of the front camera, and the success check.
"""

import math
import os

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_apply_inverse, quat_from_matrix

from leisaac.utils.domain_randomization import domain_randomization
from simulator import ASSETS_ROOT
from simulator.assets.scenes.factory import FACTORY_CFG
from simulator.assets.scenes.parts import PartsCfg
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaEventCfg,
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)

from .conveyor import (
    BELT_TOP,
    BELT_Y,
    CONVEYOR_PARTS,
    CUP_HEIGHT,
    CUP_MASS,
    TABLE_PARTS,
    WORK_HEIGHT,
    belt_speed,
    carry_on_belt,
    set_belt_speed,
)

CUP_USD = str(ASSETS_ROOT / "scenes" / "kitchen" / "objects" / "BlueCup" / "BlueCup.usd")
BOX_USD = str(ASSETS_ROOT / "scenes" / "living_room" / "objects" / "Storage_Box" / "storage_box.usd")

# Belt speeds to record, in cm/s. Round 1 records with BELT_SPEED_CM_S=4.5-5.5, round 2 with the default. The test
# (eval/conveyor_pick_eval.py) uses 3-8 cm/s.
_slowest, _fastest = (float(v) / 100 for v in os.environ.get("BELT_SPEED_CM_S", "2.5-8.5").split("-"))
BELT_SPEED_RANGE = (_slowest, _fastest)


def _look_at(eye, target) -> tuple[float, ...]:
    """Rotation (w, x, y, z) of a camera at ``eye`` that looks at ``target``."""
    return tuple(quat_from_matrix(create_rotation_matrix_from_view(torch.tensor([eye]), torch.tensor([target])))[0].tolist())


@configclass
class ConveyorPickSceneCfg(SingleArmFrankaTaskSceneCfg):
    scene: AssetBaseCfg = FACTORY_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    # The lamp above the conveyor, so that it can be varied and recorded.
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")
    # No sky light: the hall is closed.
    light = None

    conveyor: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Conveyor", spawn=PartsCfg(parts=CONVEYOR_PARTS))
    table: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Table", spawn=PartsCfg(parts=TABLE_PARTS))

    blue_cup: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/blue_cup",
        spawn=sim_utils.UsdFileCfg(usd_path=CUP_USD, mass_props=MassPropertiesCfg(mass=CUP_MASS)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(8.725, BELT_Y, BELT_TOP + CUP_HEIGHT + 0.001)),
    )
    # On the table, next to the arm.
    storage_box: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/storage_box",
        spawn=sim_utils.UsdFileCfg(usd_path=BOX_USD, mass_props=MassPropertiesCfg(mass=0.1)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(8.62, 6.115, WORK_HEIGHT + 0.001)),
    )


def cup_in_box(env) -> torch.Tensor:
    """Success: the cup is inside the box, the gripper has let go of it, and it has come to rest."""
    cup, box, robot = env.scene["blue_cup"], env.scene["storage_box"], env.scene["robot"]

    # Same box and same limits as in the toy-blocks task: 1 cm inside the walls, not higher than the rim.
    x, y, z = quat_apply_inverse(box.data.root_quat_w, cup.data.root_pos_w - box.data.root_pos_w).unbind(dim=1)
    inside = (x > -0.1425) & (x < 0.1332) & (y > -0.0959) & (y < 0.0932) & (z > 0.0) & (z < 0.11)

    let_go = robot.data.joint_pos[:, -2:].sum(dim=1) > 0.07  # the fingers read 8 cm when open, 5.2 cm on the cup
    at_rest = cup.data.root_lin_vel_w.norm(dim=1) < 0.02
    return inside & let_go & at_rest


@configclass
class ConveyorPickObservationsCfg(SingleArmFrankaObservationsCfg):
    @configclass
    class PolicyCfg(SingleArmFrankaObservationsCfg.PolicyCfg):
        belt_speed = ObsTerm(func=belt_speed)

    policy: PolicyCfg = PolicyCfg()


@configclass
class ConveyorPickEventCfg(SingleArmFrankaEventCfg):
    # An interval of 0 s means after every simulation step.
    carry_on_belt = EventTerm(func=carry_on_belt, mode="interval", interval_range_s=(0.0, 0.0))


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(func=cup_in_box)


@configclass
class ConveyorPickEnvCfg(SingleArmFrankaTaskEnvCfg):
    scene: ConveyorPickSceneCfg = ConveyorPickSceneCfg(env_spacing=15.0)  # the hall is 11 m x 9.4 m
    observations: ConveyorPickObservationsCfg = ConveyorPickObservationsCfg()
    events: ConveyorPickEventCfg = ConveyorPickEventCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    task_description: str = "pick up the blue cup from the belt and put it in the storage box."  # set from the template
    tracked_object_names: list[str] = ["blue_cup"]
    fixed_object_names: list[str] = ["storage_box"]
    recorded_light_names: list[str] = ["rect_light"]
    object_references: dict[str, dict[str, str]] = {"blue_cup": {"name": "blue cup", "color": "blue object"}}
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    task_description_template: str = "pick up the {blue_cup} from the belt and put it in the storage box."

    # One picture does not show how fast the cup moves, so the policy also gets the belt's speed, as one more
    # number after the joint angles in observation.state. scripts/rollout.py reads this list.
    extra_state_names: list[str] = ["belt_speed"]
    # The same number again in a column of its own, for data verification.
    extra_columns: dict[str, dict] = {"belt_speed.belt": {"dtype": "float32", "shape": (1,), "names": ["speed"]}}

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 20
        self.default_feature_joint_names = self.default_feature_joint_names + self.extra_state_names

        self.viewer.eye = (7.3, 8.4, 2.1)
        self.viewer.lookat = (8.9, 6.2, 0.9)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (9.0, 6.0, WORK_HEIGHT)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)
        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            # The fingers close along the belt, with the same start pose as in the other tasks. We also tried a
            # quarter turn, so that they close across the belt. Then the arm may aim less far wrong along the belt
            # (8 cm/s): the range that still works is 25 mm wide instead of 40 mm.
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }
        # The front camera stands on the other side of the conveyor and looks back at the arm, as in the cutlery and
        # toy-blocks tasks. The belt then runs from right to left through the picture.
        eye, target = (8.85, 7.80, 1.85), (8.85, 6.35, 1.02)
        self.scene.front.offset.pos = eye
        self.scene.front.offset.rot = _look_at(eye, target)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 30.0

        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(
                    pose_ranges={"blue_cup": {"x": (-0.075, 0.075), "y": (-0.02, 0.02), "z": (0.0, 0.0)}},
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
                # After the cup's position: placing the cup also stops it.
                EventTerm(func=set_belt_speed, mode="reset", params={"speed_range": BELT_SPEED_RANGE}),
            ],
        )

    def build_lerobot_frame(self, episode_data, dataset_cfg) -> dict:
        frame = super().build_lerobot_frame(episode_data, dataset_cfg)
        obs = episode_data._data["obs"]
        extra = [obs[name][-1] for name in self.extra_state_names]
        frame["observation.state"] = torch.cat([obs["joint_pos"][-1], *extra]).cpu().numpy()
        frame["belt_speed.belt"] = obs["belt_speed"][-1].cpu().numpy()
        return frame
