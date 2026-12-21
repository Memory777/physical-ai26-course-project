# Conveyor Pick: our own task

In a factory hall, a blue cup rides past on a conveyor. The arm has to catch it while it moves, and put it in the
storage box next to the arm. The belt runs at a different speed in every episode.

- Task id: `HCIS-ConveyorPick-SingleArm-v0`
- Task text: "pick up the blue cup from the belt and put it in the storage box." (or "the blue object")

## 1. What is new, and what comes from the course tasks

| Part | Where it comes from |
|---|---|
| Arm, its start pose, gripper settings, wrist camera, cup | Cup stacking (task 1), unchanged |
| Storage box and the "inside the box" limits | Toy blocks collection (task 3) |
| Factory hall | New: `assets/scenes/factory.py`, built from simple parts (`parts.py`), no 3D file to download |
| Conveyor and work table | New: `tasks/conveyor_pick/conveyor.py` |
| Front camera | Moved: across the conveyor, looking back at the arm, as in tasks 2 and 3 |
| Catching plan and arm control | New: `utils/catch_plan.py`, `datagen/state_machine/conveyor_pick.py` |
| Belt speed as an input of the policy | New: the 10th number of `observation.state` |
| Belt speed in the verification tool | New axis "Object Motion": `data_verification/axes/object_motion/` |

The conveyor is 5 m long and 0.5 m wide. The base of the arm, the table top and the belt are all 90 cm above the floor.
The table holds only the arm and the storage box.

## 2. Success and test conditions

An episode succeeds when, within 20 s, all of these are true at the same moment:

1. The cup is inside the box: at least 1 cm from the walls, and not above the rim.
2. The gripper has let go (fingers more than 7 cm apart; they are about 5 cm apart on the cup).
3. The cup lies still (slower than 2 cm/s).

Without rules 2 and 3, holding the cup inside the box would already count.

| Drawn at every reset | Recorded | Tested (`eval/conveyor_pick_eval.py`) |
|---|---|---|
| Belt speed, round 1 | 4.5-5.5 cm/s | 3-8 cm/s |
| Belt speed, round 2 | 2.5-8.5 cm/s | 3-8 cm/s |
| Cup start along the belt | +-7.5 cm | +-6.5 cm |
| Cup start across the belt | +-2 cm | +-1.5 cm |
| Ceiling lamp | 2500-8000, 3000-6500 K | the same |

The test always uses seed 42 and 50 episodes. Every value depends only on the seed and the episode number, so all
models get the same 50 cups, also with a different number of robots at the same time.

## 3. The belt

Isaac Sim has a conveyor feature ("surface velocity"). We tested it: when the physics runs on the GPU, the cup falls
through the belt. So the belt is a still block without friction, and after every simulation step the cup gets a push
like the friction of a running belt: towards the belt's speed, and never harder than 0.5 x the cup's weight. The cup
then moves at the wanted speed to within 0.1 cm/s. The belt surface itself does not visibly move.

Every hall is closed, so the lamp of one robot does not shine into the hall of another. We checked this: the picture of
one robot stays the same when the lamps of the other seven are switched off.

## 4. How the arm catches the cup

The belt speed `v` is known, so the place of the cup at a later time `T` is too:

    cup(T) = cup(now) + v * (T - now)

The hand must be at that place at time `T` with the same speed as the cup. Seen from the hand, the cup then stands
still. The plan is a smooth curve through these moments:

| Time (s) | Hand |
|---|---|
| 0 - 2.8 | moves to above the place where the cup will be, and takes over the belt speed |
| 2.8 - 3.8 | goes down while moving along with the cup |
| 3.8 - 4.2 | closes the fingers, still moving along |
| 4.2 - 8.0 | lifts the cup and carries it to the box |
| 8.0 - 9.8 | lowers it, lets go, moves up |

Until the fingers close, the plan is worked out again in every step from where the cup really is.

The arm cannot follow this plan by itself: its motors lag behind a moving target (about 1 cm at 8 cm/s), and the arm
is heavy, so it swings past the target when it brakes. We therefore work out the force every motor needs from the
arm's weight in its current pose (computed torque control).

| Arm control | Largest distance between hand and plan at the grasp |
|---|---|
| Aiming ahead by the motors' delay only | 8 mm |
| With the arm's weight | 1 mm |

The grasp still works when the aim is up to 12 mm wrong in any direction (tested at 4 and 8 cm/s). We also tried turning the gripper by 90 degrees. The range along the belt was then 25 mm wide instead of
40 mm, so we kept the direction of task 1.

In the factory the scripted arm succeeded in 128 of 128 attempts: 120 with random start positions and speeds, and 8 at
the corners of the recording range.

## 5. What the policy gets

ACT looks at one moment at a time, and one picture does not show how fast the cup moves. So the belt speed (m/s) is
added to the robot state, like the reading of a speed sensor on a real belt: `observation.state` has 9 joint values
plus `belt_speed`. `scripts/rollout.py` passes it on during the test.

ACT predicts 100 steps (1.67 s) at once. In the test it predicts again after 25 steps (`H=25`), so that it sees the
moving cup more often.

## 6. Coverage check

`my_specs/conveyor_pick/object_motion.ttl`: the test range of 3-8 cm/s in 5 bins of 1 cm/s, at least 10 demos in each.
The other three specs cover the cup's start position (3 x 2 cells, 5 demos each), the light (3 x 3 cells, 5 demos each)
and the wording (10 demos each). The test report splits the success rate by belt speed.

## 7. Run it

    bash experiment/conveyor.sh record 1       # RTX GPU, about 50 minutes with 8 robots on an RTX 4070
    bash experiment/conveyor.sh check 1
    bash experiment/conveyor.sh upload 1       # demos to Hugging Face, private
    bash experiment/conveyor.sh train 1        # any CUDA GPU; stops if there is none
    bash experiment/conveyor.sh test 1         # RTX GPU

`bash experiment/conveyor.sh <step> test` does the same with 8 demos, to check a new machine in a few minutes.

Watch the scripted arm: `source scripts/sim_env.sh && python tools/try_conveyor.py --look`

## 8. To repeat our results

- [ ] Code: the commit named in the report. Environments: `make install-gen` and `make install-sim`.
- [ ] Seeds: recording 101 (round 1) and 102 (round 2), training 1000 (LeRobot's default), test 42.
- [ ] All recorded demos are used for training. There is no validation split; the test runs in the simulator, with starts that were not recorded.
- [ ] Dataset and model versions: `results/conveyor_<round>/hf_versions.txt`.
- [ ] Tests without the simulator: `tests/test_catch_plan.py`, `tests/test_object_motion.py`.
- [ ] Compare models only when they were tested on the same machine with the same number of robots at the same time.

## 9. Limits

- The belt speed is constant within an episode, and the policy is told what it is.
- The belt runs in one direction, and there is one cup at a time.
- The scripted arm uses the cup's exact position from the simulator. A real arm would need a camera for that.
