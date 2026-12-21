"""State machine for the conveyor-pick task: catch the cup on the running belt, put it in the storage box."""

from __future__ import annotations

import torch
from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_inv, quat_mul

from simulator.datagen.state_machine.cup_stacking import (
    _GRIPPER_CLOSE,
    _GRIPPER_OPEN,
    CupStackingStateMachine,
    _constant_gripper,
    _shortest_quat,
)
from simulator.tasks.conveyor_pick.conveyor_pick_env_cfg import cup_in_box
from simulator.utils.catch_plan import END_TIME, GRASP_TIME, RELEASE_TIME, hand_at, plan_catch
from simulator.utils.control import FRANKA_JOINT_DAMPING

# The motors of the arm, the same in recording and testing: force = stiffness * (target - angle) - damping * speed.
_STIFFNESS = 80.0
_DAMPING = FRANKA_JOINT_DAMPING
# How quickly the hand corrects a distance to the plan (1/s).
_CORRECTION = 8.0


class ConveyorPickStateMachine(CupStackingStateMachine):
    """Uses the arm control of the cup-stacking state machine; the plan of the motion is in ``catch_plan.py``."""

    def __init__(self) -> None:
        super().__init__()
        self._hand_start_w: torch.Tensor | None = None
        self._hand_quat_w: torch.Tensor | None = None
        self._plan: tuple[torch.Tensor, torch.Tensor] | None = None

    def success_mask(self, env) -> torch.Tensor:
        return cup_in_box(env)

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        now = self._step_count * env.step_dt

        if self._step_count == 0:
            self._hand_start_w = self._ee_pos_w(robot).clone()
            self._hand_quat_w = self._ee_quat_w(robot).clone()  # points straight down; keep it like that

        # Until the fingers close, work out the plan again in every step, from where the cup really is.
        if now < GRASP_TIME:
            cup = env.scene["blue_cup"].data.root_pos_w
            box = env.scene["storage_box"].data.root_pos_w
            belt_velocity = torch.zeros_like(cup)
            belt_velocity[:, 0] = env.belt_speed
            self._plan = plan_catch(now, cup, belt_velocity, self._hand_start_w, box)

        # Position, speed and acceleration of the hand according to the plan.
        dt = env.step_dt
        before, here, after = (hand_at(now + d, *self._plan) for d in (-dt, 0.0, dt))
        speed = (after - before) / (2 * dt)
        acceleration = (after - 2 * here + before) / dt**2

        holding = GRASP_TIME <= now < RELEASE_TIME
        gripper = _constant_gripper(env.num_envs, env.device, _GRIPPER_CLOSE if holding else _GRIPPER_OPEN)
        return torch.cat([self._follow(robot, here, speed, acceleration, dt), gripper], dim=-1)

    def _follow(self, robot, position_w, speed_w, acceleration_w, dt: float) -> torch.Tensor:
        """Joint targets that make the hand move as planned, pointing straight down.

        The cup-stacking script sends the joints straight to where they should be. The arm then lags behind a moving
        target (1 cm at 8 cm/s) and swings past it when it brakes, because it is heavy. Here we first work out the
        force each motor needs, and then the target at which the motor gives that force ("computed torque control").
        """
        to_root = quat_inv(robot.data.root_quat_w)
        jacobian = self._ee_jacobian_root(robot)
        arm = self._arm_joint_ids

        turn_w = axis_angle_from_quat(_shortest_quat(quat_mul(self._hand_quat_w, quat_inv(self._ee_quat_w(robot)))))
        error = torch.cat([quat_apply(to_root, position_w - self._ee_pos_w(robot)), quat_apply(to_root, turn_w)], dim=-1)
        planned_speed = torch.cat([quat_apply(to_root, speed_w), torch.zeros_like(speed_w)], dim=-1)
        planned_acceleration = torch.cat([quat_apply(to_root, acceleration_w), torch.zeros_like(speed_w)], dim=-1)
        real_speed = (jacobian @ robot.data.joint_vel[:, arm].unsqueeze(-1)).squeeze(-1)

        # The planned acceleration, plus a correction for where the hand is off the plan.
        acceleration = planned_acceleration + 2 * _CORRECTION * (planned_speed - real_speed) + _CORRECTION**2 * error
        joint_acceleration = self._compute_delta_joint_pos(acceleration, jacobian)
        joint_speed = self._compute_delta_joint_pos(real_speed, jacobian) + joint_acceleration * dt

        mass = robot.root_physx_view.get_generalized_mass_matrices()[:, arm][:, :, arm]
        force = (mass @ joint_acceleration.unsqueeze(-1)).squeeze(-1) + _DAMPING * joint_speed
        target = self._arm_joint_pos(robot) + joint_speed * dt + force / _STIFFNESS
        return self._clamp_arm_joint_pos(robot, target)

    def advance(self) -> None:
        self._step_count += 1
        if self._step_count / 60 >= END_TIME:
            self._episode_done = True

    def reset(self) -> None:
        super().reset()
        self._hand_start_w = None
        self._hand_quat_w = None
        self._plan = None
