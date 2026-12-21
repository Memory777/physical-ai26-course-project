"""Try the scripted arm on the conveyor task and print what happened for every robot.

    source scripts/sim_env.sh
    python tools/try_conveyor.py --headless                                     # fast, numbers only
    python tools/try_conveyor.py --headless --enable_cameras --video out.mp4    # also films robot 0
    python tools/try_conveyor.py --look                                         # watch it live in a window

Nothing is recorded: this is only for testing the task and the state machine.
"""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--rounds", type=int, default=1)
parser.add_argument("--speeds", default="", help="belt speeds in cm/s, one per robot (repeated), e.g. 3,5,8")
parser.add_argument("--start_x", default="", help="cup start in mm from the middle of its start area, along the belt")
parser.add_argument("--start_y", default="", help="the same across the belt")
parser.add_argument("--miss_x", default="0", help="aim this many mm wrong along the belt, e.g. -10,0,10")
parser.add_argument("--miss_y", default="0", help="aim this many mm wrong across the belt")
parser.add_argument("--turn", type=float, default=None, help="home angle of the last joint in degrees; the other tasks use 45")
parser.add_argument("--trace", action="store_true", help="print how far the hand is from the plan during the motion")
parser.add_argument("--look", action="store_true", help="open a window and repeat until it is closed (or Ctrl+C in the terminal)")
parser.add_argument("--video", default=None)
parser.add_argument("--seed", type=int, default=7)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.look:
    args.num_envs, args.rounds = 1, 10**6
started = time.time()
app = AppLauncher(args).app

import math
import os
import signal
import subprocess

import gymnasium as gym
import simulator.tasks  # noqa: F401
import torch
from isaaclab_tasks.utils import parse_env_cfg
from simulator.datagen.state_machine import conveyor_pick as machine
from simulator.utils.catch_plan import END_TIME, GRASP_TIME, HELD_TIME, RELEASE_TIME, TIMES, top_speed

if args.look:  # Isaac Sim does not stop by itself on Ctrl+C
    for stop in (signal.SIGINT, signal.SIGTERM):
        signal.signal(stop, lambda *_: os._exit(0))

cameras = args.enable_cameras
cfg = parse_env_cfg("HCIS-ConveyorPick-SingleArm-v0", device=args.device, num_envs=args.num_envs)
cfg.use_joint_position_actions()
cfg.seed = args.seed
cfg.recorders = None
cfg.terminations.time_out = None
cfg.terminations.success = None
if args.look:
    cfg.sim.render_interval = 2  # 30 pictures per second are enough to watch
if args.turn is not None:
    cfg.scene.robot.init_state.joint_pos["panda_joint7"] = math.radians(args.turn)
if not cameras:
    cfg.scene.front = cfg.scene.wrist = None
    cfg.observations.policy.front = cfg.observations.policy.wrist = None
env = gym.make("HCIS-ConveyorPick-SingleArm-v0", cfg=cfg).unwrapped
n, dev = env.num_envs, env.device


def per_env(text):
    values = [float(v) for v in text.split(",")]
    return torch.tensor([values[i % len(values)] for i in range(n)], device=dev)


miss = torch.stack([per_env(args.miss_x) / 1000, per_env(args.miss_y) / 1000, torch.zeros(n, device=dev)], dim=1)
if miss.any():  # make the plan aim beside the cup, to see how much error the grasp forgives
    real_plan = machine.plan_catch
    machine.plan_catch = lambda now, cup, *rest: real_plan(now, cup + miss, *rest)

arm = machine.ConveyorPickStateMachine()
film = None
with torch.inference_mode():
    arm.setup(env)
    print(f"ready after {time.time() - started:.0f} s", flush=True)
    total = 0
    for round_number in range(args.rounds):
        obs, _ = env.reset()
        arm.reset()
        cup, box, robot = env.scene["blue_cup"], env.scene["storage_box"], env.scene["robot"]
        if args.speeds:
            env.belt_speed[:] = per_env(args.speeds) / 100
            velocity = torch.zeros(n, 6, device=dev)
            velocity[:, 0] = env.belt_speed
            cup.write_root_velocity_to_sim(velocity)
        origin = env.scene.env_origins
        if args.start_x or args.start_y:
            pose = cup.data.root_state_w[:, :7].clone()
            middle = cup.data.default_root_state[:, :2] + origin[:, :2]
            pose[:, 0] = middle[:, 0] + per_env(args.start_x or "0") / 1000
            pose[:, 1] = middle[:, 1] + per_env(args.start_y or "0") / 1000
            cup.write_root_pose_to_sim(pose)
        start, box_start = cup.data.root_pos_w - origin, (box.data.root_pos_w - origin).clone()
        log = {k: [] for k in ("hand", "plan", "cup", "fingers", "upright")}
        while not arm.is_episode_done:
            if args.video and film is None:
                film = subprocess.Popen(
                    "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1280x480 -r 30 -i - -c:v libx264 -crf 23 -pix_fmt yuv420p".split()
                    + [args.video], stdin=subprocess.PIPE)
            step_started = time.time()
            obs, *_ = env.step(arm.get_action(env))
            if args.look:  # real speed, and stop when the window is closed
                time.sleep(max(0.0, env.step_dt - (time.time() - step_started)))
                if not app.is_running():
                    os._exit(0)
            log["plan"].append(machine.hand_at((arm.step_count + 1) * env.step_dt, *arm._plan) - origin)
            if film and arm.step_count % 2 == 0:
                picture = torch.cat([obs["policy"]["front"][0], obs["policy"]["wrist"][0]], dim=1)
                film.stdin.write(picture.to(torch.uint8).cpu().numpy().tobytes())
            arm.advance()
            log["hand"].append(arm._ee_pos_w(robot) - origin)
            log["cup"].append(cup.data.root_pos_w - origin)
            log["fingers"].append(robot.data.joint_pos[:, -2:].sum(dim=1))
            log["upright"].append(-cup.data.projected_gravity_b[:, 2])
        log = {k: torch.stack(v).cpu() for k, v in log.items()}  # time, robot, value
        good = arm.success_mask(env).cpu()
        total += int(good.sum())

        at = lambda seconds: min(int(seconds * 60) - 1, len(log["cup"]) - 1)
        g, h, r = at(GRASP_TIME), at(HELD_TIME), at(RELEASE_TIME)
        print(f"\nround {round_number + 1}: {int(good.sum())}/{n} cups in the box")
        reach, carry = top_speed(*arm._plan, 0.0, GRASP_TIME), top_speed(*arm._plan, HELD_TIME, END_TIME)
        print("robot   | belt  real cup speed | hand's top speed: to the cup, to the box | cup start -> grasp (x) | hand minus cup at the grasp: along, across, up | "
              "finger gap holding | cup height: held, carried, end | box moved | result")
        for i in range(n):
            speed = (log["cup"][g, i, 0] - log["cup"][29, i, 0]) / ((g - 29) / 60)
            d = 1000 * (log["hand"][g, i] - log["cup"][g, i])
            print(f"   {i:2d}   | {100 * env.belt_speed[i]:4.1f}  {100 * speed:5.2f} cm/s     | {100 * reach[i]:4.0f}, {100 * carry[i]:4.0f} cm/s                       | {start[i, 0]:.3f} -> {log['cup'][g, i, 0]:.3f}         |"
                  f" {d[0]:+6.1f} {d[1]:+6.1f} {d[2]:+6.1f} mm                     | {1000 * log['fingers'][h, i]:5.1f} mm           |"
                  f" {log['cup'][h, i, 2]:.3f}  {log['cup'][at(TIMES[5]), i, 2]:.3f}  {log['cup'][-1, i, 2]:.3f} m         |"
                  f" {1000 * (box.data.root_pos_w[i] - origin[i] - box_start[i]).norm():5.1f} mm  | {'OK' if good[i] else 'MISSED'}"
                  + (f"   (aimed {1000 * miss[i, 0]:+.0f}, {1000 * miss[i, 1]:+.0f} mm wrong)" if miss.any() else ""), flush=True)
        if args.trace:
            print("hand minus plan in mm (along, across, up), at these seconds:")
            for seconds in (0.5, 1.0, 1.5, 2.0, 2.5, 2.8, 3.0, 3.3, 3.6, 3.8, 4.2, 5.0, 6.3, 7.6):
                e = 1000 * (log["hand"][at(seconds)] - log["plan"][at(seconds)])
                print(f"  {seconds:3.1f} s  " + "   ".join(f"({e[i, 0]:+5.1f} {e[i, 1]:+5.1f} {e[i, 2]:+5.1f})" for i in range(min(n, 4))))
    print(f"\nTOTAL {total}/{n * args.rounds}   ({time.time() - started:.0f} s)", flush=True)
    if film:
        film.stdin.close()
        film.wait()
        print("video:", os.path.abspath(args.video))
os._exit(0)  # Isaac Sim can hang while closing
