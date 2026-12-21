#!/usr/bin/env bash
# Cup stacking experiment: one command per step, nothing to edit.
#
#   bash experiment/run.sh <step> <round>
#
# Rounds:
#   test   3 demos, short training, 2 test runs (checks that everything works)
#   a      ~100 demos with the default recording settings
#   b      ~100 demos recorded over the test area (record_area.patch, CUP_RECORD_AREA=test)
#   c      round b grown to ~200 demos
#   abc    a, b and c at the same time (record, train, test), or one after another (check, save)
#
# Steps:
#   record   record demos (run it again to add 20 more attempts); "record abc" also checks
#   check    photos and video of the data, coverage check, upload the data
#   train    train ACT
#   test     run the trained model on the test (round a also on its own range)
#   save     copy results into results/, commit, push, upload the model
#   all      record, check, train and test one after another (no save)
#
# Options (put them in front of the command):
#   STEPS=40000   training steps; by default the number "train test" suggested
#   H=50          actions per prediction in the test (default: the model's 100)
#   ENVS=16       robots at the same time in one recording or test (default 16)
#   ATTEMPTS=80   attempts when "record" runs again on a round (default 20)
#   VIDEOS=50     film the first robot of each test group, among the first 50 episodes
#                 (16 robots per group -> about 4 videos in outputs/videos/, 0 = none)
#
# Everything a step prints is also saved in results/round_<round>/.

set -eo pipefail
me="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."                       # the repository root

step="$1"
round="$2"
if [ -z "$step" ] || [ -z "$round" ]; then
    sed -n '2,29p' "$0"
    exit 1
fi
# Your Hugging Face name. Some terminals (like a new tmux window) skip ~/.bashrc,
# so if HF_USER is empty, ask the Hugging Face login instead.
if [ -z "$HF_USER" ]; then
    HF_USER=$(NO_COLOR=1 .venv/bin/hf auth whoami 2>&1 | head -n1 | awk '$1 == "user:" {print $2}' || true)
fi
if [ -z "$HF_USER" ]; then
    echo "Not logged in to Hugging Face. Run: .venv/bin/hf auth login"
    exit 1
fi
export HF_USER

# ---- Settings of each round -------------------------------------------------
case "$round" in
    test) data=cup-test; attempts=3;   envs=1; seed=1;  runs=2  ;;
    a)    data=cup-a;    attempts=120; envs=16; seed=1;  runs=50 ;;
    b)    data=cup-b;    attempts=120; envs=16; seed=11; runs=50 ;;
    c)    data=cup-c;    attempts=120; envs=16; seed=21; runs=50 ;;
    abc)  ;;
    *)    echo "Unknown round '$round'. Use: test, a, b, c or abc"; exit 1 ;;
esac
envs=${ENVS:-$envs}
dataset="datasets/$HF_USER/$data"
model="outputs/train/act_$round"
checkpoint="$model/checkpoints/last/pretrained_model"
results="results/round_$round"
if [ "$round" != abc ]; then mkdir -p "$results"; fi
now() { date +%Y%m%d-%H%M%S; }

state_machine=packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py
recording_cfg=packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py

prepare_code() {   # the code changes the recordings need (safe to run again)
    # The strict success check (setup_experiment.patch) is used in every round.
    # Each of its files is added only if it is missing.
    if ! grep -q _SUCCESS_Z_RANGE "$state_machine"; then
        git apply --include="$state_machine" experiment/setup_experiment.patch
        echo "Applied the strict success check (setup_experiment.patch)."
    fi
    for f in eval/cup_stacking_round_a_range.py my_specs/object_pose.ttl \
             my_specs/image_augmentation.ttl my_specs/object_property.ttl; do
        if [ ! -f "$f" ]; then
            git apply --include="$f" experiment/setup_experiment.patch
            echo "Added $f (setup_experiment.patch)."
        fi
    done
    # An older version of this script switched to round B by editing the settings; undo that.
    if grep -q '"x": (-0.12, 0.12),' "$recording_cfg"; then
        git apply -R experiment/round_b.patch
        echo "Undid round_b.patch."
    fi
    # A switch in the settings: CUP_RECORD_AREA=test records over the test area (rounds b and c).
    if ! grep -q TEST_AREA "$recording_cfg"; then
        git apply experiment/record_area.patch
        echo "Applied record_area.patch (round b and c settings behind a switch)."
    fi
}

prepare_video() {   # rollout.py option --video_dir (rollout_video.patch, safe to run again)
    if ! grep -q video_dir scripts/rollout.py; then
        git apply experiment/rollout_video.patch
        echo "Applied rollout_video.patch (test videos)."
    fi
}

episodes() {   # number of episodes saved in the dataset (0 if none)
    python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['total_episodes'])" \
        "$dataset/meta/info.json" 2>/dev/null || echo 0
}

in_sim() {     # run a command in the simulator environment
    ( set +e +o pipefail; source scripts/sim_env.sh > /dev/null || exit 1; "$@" )
}

GEN=.venv/bin
need_gen() {   # check, train and save need the general environment
    if [ ! -x "$GEN/python" ]; then
        echo "The general environment (.venv) is missing. Run: make install-gen"
        exit 1
    fi
}

# ---- Steps -------------------------------------------------------------------
do_record() {
    # A mark left from last time means that recording was stopped halfway (Ctrl+C or a snapshot).
    # Its data may be cut off, so rounds b and c start that recording again from the beginning.
    if [ -f "$results/recording_now" ] && { [ "$round" = b ] || [ "$round" = c ]; } && [ -d "$dataset" ]; then
        echo "The last round $round recording was stopped halfway. Deleting it and starting again."
        rm -rf "$dataset"
    fi
    touch "$results/recording_now"    # tells check and train in another window to wait
    prepare_code
    # Round a records with the default settings, rounds b and c over the test area.
    area=default
    if [ "$round" = b ] || [ "$round" = c ]; then area=test; fi

    resume=""
    if [ "$round" = test ]; then
        rm -rf "$dataset"                             # the test round always starts fresh
    elif [ "$round" = c ] && [ ! -d "$dataset" ]; then
        [ -d "datasets/$HF_USER/cup-b" ] || { echo "Record round b first."; exit 1; }
        cp -r "datasets/$HF_USER/cup-b" "$dataset"    # round c = a copy of round b, plus more
        resume="--resume"
    elif [ -d "$dataset" ]; then
        resume="--resume"
        attempts=${ATTEMPTS:-20}                      # run again: 20 more attempts
        seed=$(date +%s)                              # new starts, not the same ones again
    fi
    have=$(episodes)
    # With --resume, the episodes already saved count toward --num_demos.
    total=$((have + attempts))
    [ -n "$resume" ] || total=$attempts

    echo "Recording $dataset ($area area): $attempts attempts on $envs robots (already saved: $have), seed $seed"
    start=$SECONDS
    in_sim env CUP_RECORD_AREA="$area" python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 \
        --num_demos "$total" --num_envs "$envs" --seed "$seed" $resume \
        --device cuda --enable_cameras --headless \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id "$HF_USER/$data" \
        2>&1 | tee "$results/record_$(now).txt"
    echo
    echo "Episodes saved in $dataset: $(episodes) (recording took $(( (SECONDS - start) / 60 )) minutes)"
    if [ "$round" != test ] && [ "$(episodes)" -lt 100 ]; then
        echo "Fewer than 100. Run this again to add 20 more attempts: bash experiment/run.sh record $round"
    fi
    rm -f "$results/recording_now"
}

wait_for_recording() {   # if another window is still recording this round, wait until it is done
    said=no
    while [ -f "$results/recording_now" ] || [ ! -d "$dataset" ] ||
          pgrep -f "lerobot_dataset_repo_id $HF_USER/$data( |\$)" > /dev/null; do
        if [ "$said" = no ]; then
            echo "Waiting for the round $round recording to finish (checking every minute)."
            echo "If the recording window stopped with an error, press Ctrl+C here and fix that first."
            said=yes
        fi
        sleep 60
    done
}

do_check() {
    need_gen
    wait_for_recording
    $GEN/python tools/look_at_data.py "$dataset"
    $GEN/python scripts/store.py ingest --dataset "$dataset"
    $GEN/python scripts/store.py verify --store "stores/$data" \
        --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl \
        2>&1 | tee "$results/verify.txt" || true      # a "NOT met" result is an answer, not an error
    if [ "$round" != test ]; then
        $GEN/hf upload "$HF_USER/$data" "$dataset" --repo-type dataset --private
    fi
    echo "Photos and video: look/$data/   Coverage report: $results/verify.txt"
}

do_train() {
    need_gen
    wait_for_recording
    if [ "$round" = test ]; then
        rm -rf "$model"
        steps=2000; save_every=1000; wandb=false
    else
        steps=${STEPS:-$(cat experiment/steps.txt 2>/dev/null || echo 40000)}
        last=$(basename "$(readlink "$model/checkpoints/last" 2>/dev/null)" 2>/dev/null)
        if [ -f "$model/finished" ] || { [[ "$last" =~ ^[0-9]+$ ]] && [ "$((10#$last))" -eq "$steps" ]; }; then
            echo "Round $round is already trained. To train again, first move it: mv $model ${model}_old"
            return 0
        fi
        if [ -d "$model" ]; then
            echo "The last round $round training was stopped halfway. Moving it to ${model}_stopped and starting again."
            rm -rf "${model}_stopped"
            mv "$model" "${model}_stopped"
        fi
        save_every=10000; wandb=true
    fi
    # With two or more GPUs, train on the last one (or the one "train abc" picked).
    gpus=$(nvidia-smi -L 2>/dev/null | wc -l || true)
    gpu=""
    if [ "$gpus" -gt 1 ]; then gpu="CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-$((gpus - 1))}"; fi
    workers=${WORKERS:-8}     # data loading processes; "train abc" shares the CPU between the 3
    echo "Training ACT on $dataset for $steps steps -> $model ${gpu:+(GPU ${gpu#*=})}"
    start=$SECONDS
    env $gpu $GEN/lerobot-train \
        --dataset.repo_id="$HF_USER/$data" --dataset.root="$dataset" \
        --policy.type=act --policy.device=cuda \
        --policy.chunk_size=100 --policy.n_action_steps=100 \
        --batch_size=8 --steps="$steps" --save_freq="$save_every" --num_workers="$workers" \
        --output_dir="$model" --job_name="act_$round" \
        --wandb.enable="$wandb" --policy.push_to_hub=false \
        2>&1 | tee "$results/train_$(now).txt"
    minutes=$(( (SECONDS - start) / 60 ))
    touch "$model/finished"
    echo "Training took $minutes minutes."
    if [ "$round" = test ]; then
        # Pick the number of steps that takes about 2 hours alone (about 3 to 4 hours when
        # "train abc" trains the three rounds together), between 20000 and 100000.
        suggested=$(( 2000 * 120 / (minutes > 0 ? minutes : 1) / 5000 * 5000 ))
        if [ "$suggested" -lt 20000 ]; then suggested=20000; fi
        if [ "$suggested" -gt 100000 ]; then suggested=100000; fi
        echo "$suggested" > experiment/steps.txt
        echo "Rounds a, b and c will train for $suggested steps (saved in experiment/steps.txt)."
    fi
}

rollout() {    # rollout <test file> <name of the result files>
    [ -d "$checkpoint" ] || { echo "No trained model yet. Run: bash experiment/run.sh train $round"; exit 1; }
    horizon=""
    name="$2"
    if [ -n "$H" ]; then horizon="--policy_action_horizon=$H"; name="${name}_h$H"; fi
    if grep -qs 'Final success rate' "$results/$name.txt" && [ "$results/$name.txt" -nt "$checkpoint" ]; then
        echo "$name: already tested. $(grep 'Final success rate' "$results/$name.txt" | tail -1)"
        return 0
    fi
    videos="outputs/videos/round_$round/$name"
    rm -rf "$videos"
    in_sim python scripts/rollout.py --task="$1" --policy_type=lerobot-act \
        --policy_checkpoint_path="$checkpoint" $horizon \
        --device=cuda --enable_cameras --headless \
        --num_envs="$envs" --eval_rounds="$runs" \
        --video_dir="$videos" --video_episodes="${VIDEOS:-50}" \
        2>&1 | tee "$results/$name.txt"
    log=$(grep -o 'outputs/rollout/[0-9-]*\.jsonl' "$results/$name.txt" | tail -1 || true)
    if [ -n "$log" ] && [ -f "$log" ]; then cp "$log" "$results/$name.jsonl"; fi
    if [ -n "$log" ] && [ -f "$log" ] && [ -d "stores/$data" ]; then
        $GEN/python scripts/store.py compare --store "stores/$data" \
            --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
            --rollout-log "$log" 2>&1 | tee "$results/${name}_compare.txt" || true
    fi
    echo
    echo "$name: $(grep 'Final success rate' "$results/$name.txt" | tail -1 || true)"
}

do_test() {
    prepare_video
    rollout eval/cup_stacking_eval.py test
    if [ "$round" = a ]; then
        rollout eval/cup_stacking_round_a_range.py own_range
    fi
    echo
    echo "Results of round $round:"
    grep -H 'Final success rate' "$results"/*.txt || true
}

do_save() {
    mkdir -p "$results/data"
    if [ -d "stores/$data/figures" ]; then cp -r "stores/$data/figures" "$results/data/"; fi
    for f in summary.txt sheet.png starts.png; do
        if [ -f "look/$data/$f" ]; then cp "look/$data/$f" "$results/data/"; fi
    done
    if [ -z "$(git config user.email)" ]; then
        echo "Git does not know your name yet. Run:"
        echo "  git config --global user.name Memory777 && git config --global user.email Memory777@users.noreply.github.com"
        exit 1
    fi
    if git remote get-url origin | grep -q HCIS-lab; then
        echo "origin is the course repository, not your fork. Run:"
        echo "  git remote set-url origin https://github.com/Memory777/physical-ai26-course-project.git"
        exit 1
    fi
    if [ "$round" != test ] && [ -d "$checkpoint" ]; then
        $GEN/hf upload "$HF_USER/act-cup-$round" "$checkpoint" --repo-type model --private
    fi
    if [ "$round" != test ]; then
        # The version (commit hash) of the dataset and the model on Hugging Face, for the report.
        $GEN/python -c '
import sys
from huggingface_hub import HfApi
for repo, kind in [(sys.argv[1], "dataset"), (sys.argv[2], "model")]:
    try:
        print(kind, repo, HfApi().repo_info(repo, repo_type=kind).sha)
    except Exception:
        print(kind, repo, "not uploaded yet")
' "$HF_USER/$data" "$HF_USER/act-cup-$round" | tee "$results/hf_versions.txt" || true
    fi
    git add experiment eval my_specs packages results tools scripts/rollout.py
    if [ -f scripts/rollout_video.py ]; then git add scripts/rollout_video.py; fi
    if git diff --cached --quiet; then
        echo "(nothing new to commit)"
    else
        git commit -m "Round $round results"
    fi
    git push origin main
    echo "Saved. Safe to snapshot and release."
}

# ---- All three rounds at once ---------------------------------------------------
lane() {      # lane <file> <job>...: run "run.sh <job>" one after another, printing into <file>
    local file=$1; shift
    for job in "$@"; do
        echo "=== run.sh $job ($(date +%H:%M)) ==="
        # shellcheck disable=SC2086
        bash "$me" $job || { echo "=== run.sh $job FAILED ==="; return 1; }
    done > "$file" 2>&1
}

watch_machine() {   # every 30 s: use of each GPU and of the CPU, for the report
    local cpus
    cpus=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 0)
    echo "time,gpu,gpu_use_percent,gpu_memory_mib,cpu_load_1min,cpus" > "$1"
    while true; do
        t=$(date +%H:%M:%S)
        load=$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo 0)
        gpus=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null || true)
        if [ -z "$gpus" ]; then gpus=",,"; fi
        echo "$gpus" | while IFS=', ' read -r i use memory; do
            echo "$t,$i,$use,$memory,$load,$cpus"
        done >> "$1"
        sleep 30
    done
}

run_abc() {
    mkdir -p results/round_a results/round_b results/round_c
    files=(); pids=(); watcher=""
    case "$step" in
        record)
            prepare_code       # once, before the two recordings start
            lane results/round_a/screen_record.log "record a" "check a" & pids+=($!)
            files+=(results/round_a/screen_record.log)
            lane results/round_b/screen_record.log "record b" "check b" "record c" "check c" & pids+=($!)
            files+=(results/round_b/screen_record.log) ;;
        train|test)
            if [ "$step" = test ]; then prepare_video; fi    # once, before the three tests start
            watch_machine "results/machine_$step.csv" & watcher=$!
            trap 'kill $watcher 2>/dev/null || true' EXIT
            gpus=$(nvidia-smi -L 2>/dev/null | wc -l || true)
            cpus=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 12)
            workers=$(( cpus / 3 )); [ "$workers" -le 8 ] || workers=8; [ "$workers" -ge 2 ] || workers=2
            i=0
            for r in a b c; do
                gpu=0
                if [ "$gpus" -gt 1 ]; then gpu=$(( i % gpus )); fi
                TRAIN_GPU=$gpu WORKERS=$workers lane "results/round_$r/screen_$step.log" "$step $r" & pids+=($!)
                files+=("results/round_$r/screen_$step.log")
                i=$((i + 1))
            done ;;
        check|save)
            for r in a b c; do bash "$me" "$step" "$r"; done
            return ;;
        *)  echo "Use abc with: record, check, train, test or save"; exit 1 ;;
    esac
    echo "Started $step for rounds a, b and c at $(date +%H:%M). This window shows the result at the end."
    echo "To watch one while it runs, open a new window (Ctrl+B, then C) and run for example:"
    echo "  tail -f ${files[0]}"
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    echo
    if [ -n "$watcher" ]; then kill "$watcher" 2>/dev/null || true; fi
    echo "Finished at $(date +%H:%M):"
    if [ "$step" = test ]; then
        grep -H "Final success rate" results/round_[abc]/test*.txt results/round_a/own_range*.txt 2>/dev/null || true
    fi
    grep -h "Episodes saved\|Fewer than\|Training took\|already trained\|FAILED" "${files[@]}" || true
    if [ "$failed" = 1 ]; then
        echo "Something failed. Look at the end of these files: ${files[*]}"
        exit 1
    fi
}

if [ "$round" = abc ]; then
    run_abc
    exit 0
fi

case "$step" in
    record) do_record ;;
    check)  do_check ;;
    train)  do_train ;;
    test)   do_test ;;
    save)   do_save ;;
    all)    do_record; do_check; do_train; do_test ;;
    *)      echo "Unknown step '$step'. Use: record, check, train, test, save or all"; exit 1 ;;
esac
