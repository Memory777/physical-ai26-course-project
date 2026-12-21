#!/usr/bin/env bash
# Conveyor task: one command per step, nothing to edit.
#
#   bash experiment/conveyor.sh <step> <round>
#
# Rounds (the same number of demos, only the belt speed differs):
#   1      belt at 4.5-5.5 cm/s
#   2      belt at 2.5-8.5 cm/s
#   test   8 demos, 300 training steps, 8 test runs (checks that everything works)
#
# Steps:
#   record     record demos with the scripted arm                    (RTX 4070 or L40S, not A100)
#   check      pictures and coverage check of the demos
#   upload     put the demos and the trained model on Hugging Face (private)
#   download   get the demos on another machine
#   train      train ACT; stops at once if there is no GPU
#   test       test the model at 3-8 cm/s, success per belt speed    (RTX 4070 or L40S, not A100)
#
# Options (put them in front of the command):
#   ENVS=8         robots at the same time: 8 on the 4070 (default), 16 on the L40S
#   DEMOS=120      demos to record
#   STEPS=100000   training steps
#   H=25           actions per prediction in the test; fewer = the arm looks at the cup more often
#
# Everything a step prints is also saved in results/conveyor_<round>/.

set -eo pipefail
cd "$(dirname "$0")/.."

step="$1"
round="$2"
case "$round" in
    1)    speeds=4.5-5.5; seed=101; demos=120; steps=100000; runs=50 ;;
    2)    speeds=2.5-8.5; seed=102; demos=120; steps=100000; runs=50 ;;
    test) speeds=2.5-8.5; seed=1;   demos=8;   steps=300;    runs=8 ;;
    *)    sed -n '2,26p' "$0"; exit 1 ;;
esac
HF_USER=${HF_USER:-Memory777-AI}
envs=${ENVS:-8}
demos=${DEMOS:-$demos}
steps=${STEPS:-$steps}
horizon=${H:-25}
data="conveyor-$round"
dataset="datasets/$HF_USER/$data"
model="outputs/train/act_conveyor_$round"
checkpoint="$model/checkpoints/last/pretrained_model"
results="results/conveyor_$round"
specs=my_specs/conveyor_pick
PY=.venv/bin/python
mkdir -p "$results"
now() { date +%Y%m%d-%H%M%S; }

in_sim() {     # run a command in the simulator environment
    ( set +e +o pipefail; source scripts/sim_env.sh > /dev/null || exit 1; "$@" )
}

need_gpu() {   # LeRobot only prints a warning when it finds no GPU, and then trains on the CPU for days
    $PY - <<'PYTHON' || { echo "PyTorch cannot use a GPU here, so I stop."; exit 1; }
import sys, torch
if not torch.cuda.is_available():
    sys.exit(1)
x = torch.rand(2000, 2000, device="cuda")
print("Training on the GPU:", torch.cuda.get_device_name(0), "| test calculation ran on", (x @ x).device)
PYTHON
}

hugging_face() {   # hugging_face <upload|download>; uses IPv4 only, because IPv6 hangs on some machines
    $PY - "$1" "$HF_USER" "$round" "$dataset" "$checkpoint" <<'PYTHON'
import os, socket, sys
real = socket.getaddrinfo
socket.getaddrinfo = lambda host, port, family=0, *rest, **more: real(host, port, socket.AF_INET, *rest, **more)
from huggingface_hub import HfApi

what, user, round_, dataset, checkpoint = sys.argv[1:]
api = HfApi()
if what == "download":
    print(api.snapshot_download(f"{user}/conveyor-{round_}", repo_type="dataset", local_dir=dataset))
    sys.exit()
for folder, repo, kind in ((dataset, f"{user}/conveyor-{round_}", "dataset"), (checkpoint, f"{user}/act-conveyor-{round_}", "model")):
    if os.path.isdir(folder):
        api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
        commit = api.upload_folder(repo_id=repo, repo_type=kind, folder_path=os.path.realpath(folder))
        print(kind, repo, "version", commit.oid)   # the report needs these versions
PYTHON
}

case "$step" in
    record)
        if [ -f "$results/recording_now" ] && [ -d "$dataset" ]; then
            echo "The last recording was stopped halfway, so its files may be damaged. Moving it aside and starting again."
            mv "$dataset" "${dataset}_stopped_$(now)"
        elif [ -d "$dataset" ]; then
            echo "$dataset already exists. To record again, first move it: mv $dataset ${dataset}_old"
            exit 1
        fi
        touch "$results/recording_now"
        start=$SECONDS
        echo "Recording $demos demos at $speeds cm/s, $envs robots at a time -> $dataset"
        in_sim env PYTHONUNBUFFERED=1 BELT_SPEED_CM_S="$speeds" python scripts/datagen/generate.py --task HCIS-ConveyorPick-SingleArm-v0 \
            --num_demos "$demos" --num_envs "$envs" --seed "$seed" --device cuda --enable_cameras --headless \
            --record --use_lerobot_recorder --lerobot_dataset_repo_id "$HF_USER/$data" \
            2>&1 | tee "$results/record_$(now).txt" | grep --line-buffered -E 'Round done|Error|Traceback'
        rm -f "$results/recording_now"
        echo "Demos saved: $($PY -c "import json; print(json.load(open('$dataset/meta/info.json'))['total_episodes'])") in $(( (SECONDS - start) / 60 )) minutes"
        ;;
    check)
        $PY tools/look_at_data.py "$dataset"           # pictures and videos of the demos in look/
        $PY scripts/store.py ingest --dataset "$dataset"
        # "NOT met" is an answer, not an error.
        $PY scripts/store.py verify --store "stores/$data" --spec $specs/object_motion.ttl $specs/object_pose.ttl \
            $specs/image_augmentation.ttl $specs/object_property.ttl 2>&1 | tee "$results/verify.txt" || true
        ;;
    upload)   hugging_face upload 2>&1 | tee -a "$results/hf_versions.txt" ;;
    download) hugging_face download ;;
    train)
        need_gpu
        wandb=true
        if [ "$round" = test ]; then wandb=false; fi
        .venv/bin/lerobot-train --dataset.repo_id="$HF_USER/$data" --dataset.root="$dataset" \
            --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 \
            --batch_size=8 --steps="$steps" --save_freq=10000 --num_workers="${WORKERS:-8}" \
            --output_dir="$model" --job_name="act_conveyor_$round" \
            --wandb.enable="$wandb" --policy.push_to_hub=false 2>&1 | tee "$results/train_$(now).txt"
        ;;
    test)
        in_sim python scripts/rollout.py --task=eval/conveyor_pick_eval.py --policy_type=lerobot-act \
            --policy_checkpoint_path="$checkpoint" --policy_action_horizon="$horizon" \
            --device=cuda --enable_cameras --headless --num_envs="$envs" --eval_rounds="$runs" \
            --video_dir="outputs/videos/conveyor_$round/h$horizon" --video_episodes=50 2>&1 | tee "$results/test_h$horizon.txt"
        log=$(grep -o 'outputs/rollout/[0-9-]*\.jsonl' "$results/test_h$horizon.txt" | tail -1)
        cp "$log" "$results/test_h$horizon.jsonl"
        if [ ! -d "stores/$data" ]; then $PY scripts/store.py ingest --dataset "$dataset"; fi
        $PY scripts/store.py compare --store "stores/$data" --spec $specs/object_motion.ttl $specs/object_pose.ttl \
            $specs/image_augmentation.ttl --rollout-log "$log" 2>&1 | tee "$results/test_h${horizon}_compare.txt" || true
        grep 'Final success rate' "$results/test_h$horizon.txt"
        ;;
    *)  echo "Unknown step '$step'. Use: record, check, upload, download, train or test"; exit 1 ;;
esac
