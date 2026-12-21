"""Save test episodes as MP4 videos, for the report and the presentation.

rollout.py uses this when it gets --video_dir. Each video shows the front camera
and the wrist camera of environment 0 side by side, the same pictures the policy sees.
The file name says if the episode succeeded, for example episode_003_succeeded.mp4.
The frames go straight to ffmpeg, so nothing big is kept in memory.
"""

import os
import shutil
import subprocess

import numpy as np


class VideoSaver:
    def __init__(self, folder, episodes, camera_keys, every=2, fps=30):
        self.folder = folder
        self.episodes = episodes          # how many episodes to film (the first ones)
        self.camera_keys = list(camera_keys)
        self.every = every                # keep every 2nd frame: 60 steps per second -> 30 fps
        self.fps = fps
        self.ffmpeg = None
        self.step = 0
        self.path = None
        if shutil.which("ffmpeg") is None:
            print("[video] ffmpeg not found, no videos are saved.", flush=True)
            self.episodes = 0
            return
        os.makedirs(folder, exist_ok=True)
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                                  capture_output=True, text=True).stdout
        # H.264 plays everywhere (PowerPoint, Keynote, browsers); mpeg4 only if H.264 is missing.
        self.codec = ["-c:v", "libx264", "-crf", "23"] if "libx264" in encoders else ["-c:v", "mpeg4", "-q:v", "4"]
        print(f"[video] saving the first {episodes} test episodes in {folder}/", flush=True)

    def add(self, policy_obs, episode):
        """Add the current camera pictures of env 0 to the video of this episode."""
        if episode >= self.episodes:
            return
        if self.ffmpeg is None:
            self._open(policy_obs, episode)
        if self.step % self.every == 0:
            pictures = [policy_obs[key][0].cpu().numpy().astype("uint8") for key in self.camera_keys]
            self.ffmpeg.stdin.write(np.concatenate(pictures, axis=1).tobytes())
        self.step += 1

    def finish(self, episode, status):
        """Close the video of this episode and put the result in its name."""
        if self.ffmpeg is None:
            return
        self.ffmpeg.stdin.close()
        self.ffmpeg.wait()
        self.ffmpeg = None
        final = os.path.join(self.folder, f"episode_{episode:03d}_{status}.mp4")
        os.replace(self.path, final)
        print(f"[video] saved {final}", flush=True)

    def _open(self, policy_obs, episode):
        height, width = policy_obs[self.camera_keys[0]].shape[1:3]
        width *= len(self.camera_keys)
        self.step = 0
        self.path = os.path.join(self.folder, f"episode_{episode:03d}.part.mp4")
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(self.fps),
             "-i", "-", *self.codec, "-pix_fmt", "yuv420p", self.path],
            stdin=subprocess.PIPE)
