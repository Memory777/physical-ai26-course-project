"""Show what a recorded dataset looks like: numbers, photos, a short video and plots.

Run it in the general environment (make launch-gen) from the repository root:

    python tools/look_at_data.py datasets/$HF_USER/cup-a
    python tools/look_at_data.py datasets/$HF_USER/cup-a --episodes 0 7 42
    python tools/look_at_data.py datasets/$HF_USER/cup-a --no-video

It only reads the dataset. Everything it makes goes to look/<dataset name>/:

    summary.txt          episode count, lengths, cameras, task texts, warnings
    episodes.csv         one row per episode: length, task text, start positions, light
    starts.png           where each object started, and the light of each episode
    sheet.png            small pictures: start, middle and end of a few episodes
    epNNN_*.png          the same pictures at full size (640 x 480)
    epNNN_video.mp4      front and wrist camera side by side (plays on a Mac)
    epNNN_joints.png     joint positions and robot commands over time

The cameras are stored as AV1 video: many episodes are joined into one MP4 file
per camera, and meta/episodes says where each episode starts and ends.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import av
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ---------------------------------------------------------------------------
# Reading the dataset


def read_dataset(root: Path):
    """Return info.json, the episode table (meta/episodes) and the per-frame columns we need."""
    info = json.loads((root / "meta" / "info.json").read_text())
    episode_files = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    if not episode_files:
        raise SystemExit(f"{root}/meta/episodes is empty: the recording was stopped before any episode was saved.")
    episodes = pd.concat([pd.read_parquet(f) for f in episode_files]).sort_values("episode_index").reset_index(drop=True)

    features = info["features"]
    factor_keys = [k for k in features if k.startswith(("object_position.", "lighting."))]
    columns = ["episode_index", "frame_index"] + factor_keys
    data_files = sorted((root / "data").glob("**/*.parquet"))
    frames = pd.concat([pd.read_parquet(f, columns=columns) for f in data_files])
    return info, episodes, frames, factor_keys


def first_frames(frames: pd.DataFrame) -> pd.DataFrame:
    """The first recorded frame of every episode (where the objects started)."""
    first = frames.sort_values(["episode_index", "frame_index"]).groupby("episode_index").head(1)
    return first.set_index("episode_index")


def video_file(root: Path, info: dict, episode_row: pd.Series, camera: str) -> Path:
    return root / info["video_path"].format(
        video_key=camera,
        chunk_index=int(episode_row[f"videos/{camera}/chunk_index"]),
        file_index=int(episode_row[f"videos/{camera}/file_index"]),
    )


def episode_frames(path: Path, start_s: float, end_s: float, fps: int):
    """Yield the decoded video frames of one episode, in order."""
    half_frame = 0.5 / fps
    with av.open(str(path)) as box:
        stream = box.streams.video[0]
        stream.thread_type = "AUTO"
        # Jump to the key frame just before the episode, then skip to its first frame.
        box.seek(int(start_s / stream.time_base), stream=stream, backward=True)
        for frame in box.decode(stream):
            if frame.time is None or frame.time < start_s - half_frame:
                continue
            if frame.time >= end_s - half_frame:
                break
            yield frame


# ---------------------------------------------------------------------------
# What we write


def write_summary(root, info, episodes, frames, factor_keys, out: Path) -> list[str]:
    fps = info["fps"]
    seconds = episodes["length"] / fps
    cameras = [k for k, f in info["features"].items() if f["dtype"] in ("video", "image")]
    lines = [
        f"Dataset: {root}",
        f"Episodes: {len(episodes)}   frames: {info['total_frames']}   frame rate: {fps} per second",
        f"Episode length: shortest {seconds.min():.1f} s, average {seconds.mean():.1f} s, longest {seconds.max():.1f} s"
        f"   (all together {seconds.sum() / 60:.1f} minutes)",
        f"Robot: {info.get('robot_type')}   LeRobot format: {info.get('codebase_version')}",
        "",
        "Columns in every frame:",
    ]
    for key, feature in info["features"].items():
        shape = "x".join(str(s) for s in feature["shape"])
        lines.append(f"  {key:32s} {feature['dtype']:8s} {shape}")

    lines += ["", "Cameras (stored as video, not as single photos):"]
    for camera in cameras:
        first_file = video_file(root, info, episodes.iloc[0], camera)
        with av.open(str(first_file)) as box:
            stream = box.streams.video[0]
            lines.append(
                f"  {camera}: {stream.codec_context.name}, {stream.width} x {stream.height}, "
                f"{float(stream.average_rate):.0f} frames per second"
            )
    lines.append("  The cameras take a new picture 30 times a second, so each picture is on two frames in a row.")

    lines += ["", "Task texts (how often each one was used):"]
    texts = Counter(t for tasks in episodes["tasks"] for t in tasks)
    for text, count in texts.most_common():
        lines.append(f"  {count:4d}  {text}")

    size_mb = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e6
    lines += ["", f"Size on disk: {size_mb:.0f} MB"]

    # Simple warnings: things that point to a broken or unusual recording.
    warnings = []
    if len(frames) != info["total_frames"]:
        warnings.append(f"The data files have {len(frames)} rows, but info.json says {info['total_frames']} frames.")
    short = episodes.loc[seconds < 2, "episode_index"].tolist()
    if short:
        warnings.append(f"Episodes shorter than 2 seconds: {short[:20]}")
    if not any(k.startswith("object_position.") for k in factor_keys):
        warnings.append("No object_position columns: this was recorded without --use_lerobot_recorder and cannot be verified.")
    if (root / "images").exists() and any((root / "images").rglob("*.png")):
        warnings.append("There are unsaved camera pictures in images/: the recording stopped early or is still running.")
    lines += ["", "Warnings:"] + ([f"  - {w}" for w in warnings] or ["  none"])

    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    return lines


def write_episode_table(episodes, first, factor_keys, fps, out: Path) -> None:
    rows = []
    for _, ep in episodes.iterrows():
        e = int(ep["episode_index"])
        row = {"episode": e, "seconds": round(ep["length"] / fps, 2), "frames": int(ep["length"]), "task": ep["tasks"][0]}
        for key in factor_keys:
            names = ["x", "y", "z"] if key.startswith("object_position.") else ["intensity", "temperature"]
            for name, value in zip(names, first.loc[e, key]):
                row[f"{key.split('.', 1)[1]}_{name}"] = round(float(value), 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False)


def plot_starts(first, factor_keys, out: Path) -> None:
    objects = [k for k in factor_keys if k.startswith("object_position.")]
    lights = [k for k in factor_keys if k.startswith("lighting.")]
    if not objects:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for key in objects:
        xy = np.stack(first[key].to_numpy())
        axes[0].scatter(xy[:, 0], xy[:, 1], s=14, label=key.split(".", 1)[1])
    axes[0].set(title="Where each object started (one dot per episode)", xlabel="x (m)", ylabel="y (m)")
    axes[0].legend()
    axes[0].set_aspect("equal", adjustable="datalim")
    for key in lights:
        values = np.stack(first[key].to_numpy())
        axes[1].scatter(values[:, 0], values[:, 1], s=14)
    axes[1].set(title="Light of each episode", xlabel="intensity", ylabel="colour temperature (K)")
    fig.tight_layout()
    fig.savefig(out / "starts.png", dpi=120)
    plt.close(fig)


def look_at_episode(root, info, ep, out: Path, make_video: bool) -> dict:
    """Save start, middle and end pictures of both cameras, and optionally a side-by-side video."""
    e, length, fps = int(ep["episode_index"]), int(ep["length"]), info["fps"]
    cameras = [k for k, f in info["features"].items() if f["dtype"] in ("video", "image")]
    wanted = {0: "start", length // 2: "middle", length - 1: "end"}
    pictures, counts = {}, {}

    streams = []
    for camera in cameras:
        start_s = float(ep[f"videos/{camera}/from_timestamp"])
        end_s = float(ep[f"videos/{camera}/to_timestamp"])
        streams.append(episode_frames(video_file(root, info, ep, camera), start_s, end_s, fps))

    writer = None
    if make_video:
        writer = av.open(str(out / f"ep{e:03d}_video.mp4"), "w")
        codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
        stream = writer.add_stream(codec, rate=30)  # the cameras change 30 times a second
        stream.width, stream.height, stream.pix_fmt = 640 * len(cameras), 480, "yuv420p"

    for i, frames_now in enumerate(zip(*streams)):
        for camera, frame in zip(cameras, frames_now):
            counts[camera] = counts.get(camera, 0) + 1
            if i in wanted:
                name = camera.split(".")[-1]
                picture = frame.to_image()
                picture.save(out / f"ep{e:03d}_{name}_{wanted[i]}.png")
                pictures[(name, wanted[i])] = picture
        if writer is not None and i % 2 == 0:
            side_by_side = np.hstack([f.to_ndarray(format="rgb24") for f in frames_now])
            for packet in stream.encode(av.VideoFrame.from_ndarray(side_by_side, format="rgb24")):
                writer.mux(packet)
    if writer is not None:
        for packet in stream.encode():
            writer.mux(packet)
        writer.close()
    return {"pictures": pictures, "decoded": counts, "length": length}


def plot_joints(root, info, ep, out: Path) -> None:
    e, fps = int(ep["episode_index"]), info["fps"]
    path = root / info["data_path"].format(chunk_index=int(ep["data/chunk_index"]), file_index=int(ep["data/file_index"]))
    table = pd.read_parquet(path, columns=["episode_index", "frame_index", "observation.state", "action"])
    table = table[table["episode_index"] == e].sort_values("frame_index")
    t = table["frame_index"].to_numpy() / fps
    state = np.stack(table["observation.state"].to_numpy())
    action = np.stack(table["action"].to_numpy())

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for j in range(7):
        line = top.plot(t, state[:, j], label=f"joint {j + 1}")[0]
        top.plot(t, action[:, j], "--", color=line.get_color(), linewidth=0.8)
    top.set(title=f"Episode {e}: arm joints (solid = measured, dashed = command)", ylabel="angle (rad)")
    top.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    bottom.plot(t, state[:, 7] + state[:, 8], label="finger opening (m)")
    bottom.plot(t, action[:, 7] * 0.04 + 0.04, "--", label="gripper command (high = open, low = close)")
    bottom.set(xlabel="time (s)", ylabel="gripper")
    bottom.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(out / f"ep{e:03d}_joints.png", dpi=110)
    plt.close(fig)


def contact_sheet(results: dict, out: Path) -> None:
    """One row per episode: front start/middle/end, then wrist start/middle/end."""
    columns = [(cam, moment) for cam in ("front", "wrist") for moment in ("start", "middle", "end")]
    w, h, label_h = 320, 240, 24
    font = ImageFont.load_default(size=15)
    sheet = Image.new("RGB", (w * len(columns), (h + label_h) * len(results)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, (e, result) in enumerate(results.items()):
        y = row * (h + label_h)
        for col, key in enumerate(columns):
            picture = result["pictures"].get(key)
            draw.text((col * w + 6, y + 4), f"episode {e}, {key[0]} camera, {key[1]}", fill="black", font=font)
            if picture is not None:
                sheet.paste(picture.resize((w, h)), (col * w, y + label_h))
    sheet.save(out / "sheet.png")


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Show what a recorded LeRobot dataset looks like.")
    parser.add_argument("dataset", type=Path, help="dataset folder, for example datasets/$HF_USER/cup-a")
    parser.add_argument("--episodes", type=int, nargs="*", help="episodes to show (default: first, middle and last)")
    parser.add_argument("--no-video", action="store_true", help="skip the side-by-side video (faster)")
    parser.add_argument("--out", type=Path, help="output folder (default: look/<dataset name>)")
    args = parser.parse_args()

    root = args.dataset.resolve()
    out = args.out or Path("look") / root.name
    out.mkdir(parents=True, exist_ok=True)

    info, episodes, frames, factor_keys = read_dataset(root)
    first = first_frames(frames)
    print("\n".join(write_summary(root, info, episodes, frames, factor_keys, out)))
    write_episode_table(episodes, first, factor_keys, info["fps"], out)
    plot_starts(first, factor_keys, out)

    count = len(episodes)
    chosen = args.episodes if args.episodes else sorted({0, count // 2, count - 1})
    results = {}
    for e in chosen:
        if not 0 <= e < count:
            print(f"Skipping episode {e}: the dataset has episodes 0 to {count - 1}.")
            continue
        ep = episodes.iloc[e]
        results[e] = look_at_episode(root, info, ep, out, make_video=not args.no_video)
        plot_joints(root, info, ep, out)
        decoded = results[e]["decoded"]
        if any(n != results[e]["length"] for n in decoded.values()):
            print(f"WARNING episode {e}: {results[e]['length']} data rows but video frames {decoded}")
    if results:
        contact_sheet(results, out)

    print(f"\nSaved to {out}/ : summary.txt, episodes.csv, starts.png, sheet.png, and for episodes {list(results)}:")
    print("  epNNN_<camera>_<start|middle|end>.png, epNNN_joints.png" + ("" if args.no_video else ", epNNN_video.mp4"))


if __name__ == "__main__":
    main()
