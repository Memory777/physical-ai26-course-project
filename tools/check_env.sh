#!/usr/bin/env bash
# Check that the course project setup on this machine is complete.
#
# Put this file in the tools/ folder of your fork, then run it from the
# repository root:
#
#     bash tools/check_env.sh          # quick check, about one minute
#     bash tools/check_env.sh --sim    # also start Isaac Sim once (a few minutes)
#
# It only looks and reports. It never installs or changes anything.
# Each line says OK, MISSING (must fix) or CHECK (have a look), with the fix.

cd "$(dirname "$0")/.." || exit 1
if [ ! -f scripts/rollout.py ] || [ ! -f requirements-sim.txt ]; then
    echo "Put this file in the tools/ folder of the course repository and run it from there."
    exit 1
fi

run_sim=no
[ "${1:-}" = "--sim" ] && run_sim=yes

problems=0
notes=0
ok()    { printf '  OK       %s\n' "$1"; }
bad()   { printf '  MISSING  %s\n' "$1"; [ -n "${2:-}" ] && printf '           fix: %s\n' "$2"; problems=$((problems + 1)); }
check() { printf '  CHECK    %s\n' "$1"; [ -n "${2:-}" ] && printf '           note: %s\n' "$2"; notes=$((notes + 1)); }
title() { printf '\n== %s ==\n' "$1"; }
has()   { command -v "$1" >/dev/null 2>&1; }
# Run a Python check with the given interpreter, show its output and count its MISSING lines.
pycheck() {
    local output
    output="$("$1" - 2>&1)"
    echo "$output"
    problems=$((problems + $(echo "$output" | grep -c '^  MISSING')))
}

# ---------------------------------------------------------------------------
title "1. Machine"

if [ -r /etc/os-release ]; then
    . /etc/os-release
    ok "System: ${PRETTY_NAME:-unknown}"
fi
glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
if [ -z "$glibc" ]; then
    bad "Could not read the glibc version (this must be a Linux machine)"
elif [ "$(printf '%s\n' 2.35 "$glibc" | sort -V | head -n1)" = "2.35" ]; then
    ok "glibc $glibc (needs 2.35 or newer)"
else
    bad "glibc $glibc is too old (needs 2.35, Ubuntu 22.04 or newer)" "use the Glows AI image 'Isaac Sim 5.1.0 Isaac Lab 2.3.2'"
fi

if has nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    gpu="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits | head -n1)"
    gpu_name="$(echo "$gpu" | cut -d, -f1 | sed 's/^ *//')"
    driver="$(echo "$gpu" | cut -d, -f2 | sed 's/^ *//')"
    memory_mb="$(echo "$gpu" | cut -d, -f3 | sed 's/^ *//')"
    ok "GPU: $gpu_name, $((memory_mb / 1024)) GB"
    case "$gpu_name" in
        *RTX*|*L40*) ok "This GPU can record and test (it has ray-tracing cores)" ;;
        *) check "This GPU ($gpu_name) can train but cannot record or test" "recording and testing need an RTX 4090 or L40S" ;;
    esac
    [ "$memory_mb" -ge 16000 ] 2>/dev/null || check "GPU memory is under 16 GB" "the project asks for 16 GB or more"
    case "$driver" in
        580.*) ok "NVIDIA driver $driver (the repository asks for 580.x)" ;;
        *) check "NVIDIA driver $driver" "the repository guide asks for 580.x, at least 580.65.06, and not 570.x or 595.x" ;;
    esac
else
    bad "nvidia-smi does not work: no NVIDIA GPU or driver" "start a GPU machine (RTX 4090) on Glows AI"
fi

free_gb="$(df -Pk . | awk 'NR==2 {print int($4 / 1024 / 1024)}')"
if [ ! -d .venv-sim ]; then
    if [ "$free_gb" -ge 60 ]; then ok "Free disk: $free_gb GB (the setup needs about 60 GB)"
    else bad "Free disk: only $free_gb GB; the setup needs about 60 GB" "delete old files, or use a machine with a bigger disk"; fi
else
    if [ "$free_gb" -ge 20 ]; then ok "Free disk: $free_gb GB for data and models"
    else check "Free disk: only $free_gb GB left" "each training run keeps several model copies; delete old outputs/train folders after uploading them"; fi
fi

if has free; then
    ram_gb="$(free -g | awk '/^Mem:/ {print $2}')"
    ok "Memory (RAM): $ram_gb GB"
fi

if [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
    bad "A Conda environment is active ($CONDA_DEFAULT_ENV)" "run: conda deactivate   (before make install-* and make launch-*)"
else
    ok "No Conda environment active"
fi

if [ -n "${DISPLAY:-}" ]; then
    ok "Desktop display is set (DISPLAY=$DISPLAY), so the Isaac Sim window can open"
else
    check "No desktop display in this terminal" "fine for --headless; for the window, open a terminal on the VNC desktop"
fi

# ---------------------------------------------------------------------------
title "2. System tools and libraries"

for tool in git make cmake gcc g++ curl; do
    if has "$tool"; then ok "$tool"; else bad "$tool" "sudo apt-get update && sudo apt-get install -y cmake build-essential git curl"; fi
done
if has uv; then
    ok "uv $(uv --version | awk '{print $2}')"
else
    bad "uv (Python package manager)" "curl -LsSf https://astral.sh/uv/install.sh | sh   then: export PATH=\"\$HOME/.local/bin:\$PATH\""
fi
if has ffmpeg; then
    ok "ffmpeg $(ffmpeg -version 2>/dev/null | head -n1 | awk '{print $3}')"
    if ffmpeg -hide_banner -decoders 2>/dev/null | grep -q -E 'libdav1d|libaom-av1| av1 '; then
        ok "ffmpeg can read AV1 video (the dataset video format)"
    else
        bad "ffmpeg cannot read AV1 video" "sudo apt-get install -y ffmpeg   (the Ubuntu package can)"
    fi
else
    bad "ffmpeg (training reads the camera videos with it)" "sudo apt-get update && sudo apt-get install -y ffmpeg"
fi
if has tmux; then ok "tmux (keeps long jobs running if you disconnect)"
else check "tmux is not installed" "sudo apt-get install -y tmux   (recommended for training)"; fi

libs="$(ldconfig -p 2>/dev/null)"
for lib in libvulkan.so.1 libGLU.so.1 libXt.so.6 libX11.so.6; do
    if echo "$libs" | grep -q "$lib"; then ok "$lib"
    else bad "$lib (Isaac Sim needs it)" "sudo apt-get install -y libvulkan1 libglu1-mesa libxt6 libx11-6"; fi
done
if ls /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 >/dev/null 2>&1 \
    && [ ! -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] && [ ! -f /etc/glvnd/egl_vendor.d/10_nvidia.json ]; then
    bad "NVIDIA EGL file (without it Isaac Sim stops with ERROR_INCOMPATIBLE_DRIVER)" "bash scripts/setup_brev_host.sh"
else
    ok "NVIDIA EGL file"
fi
if [ -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 ] && [ ! -e /usr/lib/x86_64-linux-gnu/libcuda.so ]; then
    bad "libcuda.so link (without it the physics runs on the CPU and hangs)" "sudo ln -s libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so && sudo ldconfig"
else
    ok "libcuda.so link"
fi
if [ -f /usr/share/vulkan/icd.d/nvidia_icd.json ] || [ -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
    ok "NVIDIA Vulkan driver file"
else
    check "No NVIDIA Vulkan driver file found" "if Isaac Sim fails to start, run: bash scripts/setup_brev_host.sh"
fi

# ---------------------------------------------------------------------------
title "3. Repository (your fork)"

origin="$(git remote get-url origin 2>/dev/null)"
case "$origin" in
    "") bad "No 'origin' remote (your team's fork)" "fork it on GitHub, then: git remote add origin https://github.com/YOUR-GITHUB-NAME/physical-ai26-course-project.git" ;;
    *HCIS-[Ll]ab/physical-ai26-course-project*) bad "origin is the course repository, not your fork: $origin" "fork it on GitHub, then: git remote rename origin upstream && git remote add origin https://github.com/YOUR-GITHUB-NAME/physical-ai26-course-project.git" ;;
    *) ok "origin (your fork): $origin" ;;
esac
if git remote get-url upstream >/dev/null 2>&1; then
    ok "upstream (course repository) is set"
    if git fetch -q upstream 2>/dev/null; then
        behind="$(git rev-list --count HEAD..upstream/main 2>/dev/null || echo 0)"
        if [ "$behind" = "0" ]; then ok "Up to date with the course repository"
        else check "$behind course update(s) not merged yet" "git fetch upstream && git merge upstream/main && git push origin main"; fi
    else
        check "Could not fetch the course repository" "check the internet connection"
    fi
else
    bad "No 'upstream' remote" "git remote add upstream https://github.com/HCIS-lab/physical-ai26-course-project"
fi
ok "Current commit: $(git log -1 --format='%h %ad %s' --date=short)"
changed="$(git status --porcelain | wc -l | tr -d ' ')"
[ "$changed" = "0" ] && ok "No uncommitted changes" || check "$changed file(s) changed but not committed" "commit and push them so your team has them: git status"
if git submodule status dependencies/IsaacLab 2>/dev/null | grep -q '^-'; then
    bad "Isaac Lab submodule is not downloaded" "git submodule update --init --recursive"
else
    ok "Isaac Lab submodule"
fi

# ---------------------------------------------------------------------------
title "4. General environment (.venv: training, checking data, uploads)"

GEN=.venv/bin/python
if [ ! -x "$GEN" ]; then
    bad "No .venv" "make install-gen"
else
    ok "$($GEN --version)"
    if has uv; then
        sync="$(uv sync --locked --inexact --dry-run 2>&1)"
        changes="$(echo "$sync" | grep -E '^ [-+] ')"
        # uv lists a package as "- old" and "+ new" when it would reinstall it. If old and new
        # differ only by a "+label" (like flash-attn ...+cu12torch2.7...), it is the same file.
        real="$(echo "$changes" | sed -E 's/ \(from .*\)$//; s/(==[^+ ]+)\+[^ ]+/\1/' \
                | awk 'NF { c[$2] += ($1 == "+") ? 1 : -1; line[$2] = $0 }
                       END { for (k in c) if (c[k] != 0) print line[k] }')"
        if echo "$sync" | grep -q "Would make no changes"; then
            ok "All locked packages are installed at the right versions"
        elif [ -n "$changes" ] && [ -z "$real" ]; then
            ok "All locked packages are installed (uv lists $(echo "$changes" | awk '{print $2}' | cut -d= -f1 | sort -u | tr '\n' ' ')only because of a version label, same file)"
        else
            bad "Some packages are missing or have the wrong version" "make install-gen"
            if [ -n "$changes" ]; then
                echo "$changes" | head -n 15 | sed 's/^/             /'
            else
                echo "$sync" | tail -n 3 | sed 's/^/             /'
            fi
        fi
        conflicts="$(uv pip check --python "$GEN" 2>&1)"; status=$?
        # decord 0.6.0 says "cp36" inside its wheel although the file works on any Python 3,
        # so uv always lists it. It is fine, and only the GR00T policy uses it.
        others="$(echo "$conflicts" | grep '^The package' | grep -v '`decord` was built for a different platform')"
        if [ $status -eq 0 ]; then ok "No package conflicts"
        elif [ -z "$others" ] && echo "$conflicts" | grep -q '`decord`'; then
            ok "No package conflicts (uv lists decord only because of a label in its file; it works)"
        else
            bad "Package conflicts (uv pip check --python .venv/bin/python)" "read the lines below"
            echo "$conflicts" | grep -v -E '^(Checked|Using)' | head -n 10 | sed 's/^/             /'
        fi
    fi
    pycheck "$GEN" <<'EOF'
import importlib
def ok(m): print(f"  OK       {m}")
def bad(m, fix): print(f"  MISSING  {m}\n           fix: {fix}")
for name in ("lerobot", "data_verification", "av", "matplotlib"):
    try:
        importlib.import_module(name); ok(f"import {name}")
    except Exception as e:
        bad(f"import {name}: {e}", "make install-gen")
try:
    import torch
    if torch.cuda.is_available():
        ok(f"torch {torch.__version__} sees the GPU: {torch.cuda.get_device_name(0)}")
    else:
        bad(f"torch {torch.__version__} cannot see the GPU", "check nvidia-smi, then make install-gen")
except Exception as e:
    bad(f"import torch: {e}", "make install-gen")
try:
    from torchcodec.decoders import VideoDecoder  # noqa: F401  (loads the ffmpeg libraries)
    ok("torchcodec can load ffmpeg (training reads the videos with it)")
except Exception as e:
    bad(f"torchcodec cannot load ffmpeg: {str(e).splitlines()[0][:120]}", "sudo apt-get install -y ffmpeg")
EOF
    for cmd in lerobot-train lerobot-dataset-viz hf wandb; do
        if [ -x ".venv/bin/$cmd" ]; then ok "command $cmd"; else bad "command $cmd" "make install-gen"; fi
    done
    who="$(NO_COLOR=1 .venv/bin/hf auth whoami 2>&1 | head -n1)"
    case "$who" in
        "user:"*) hf_name="$(echo "$who" | awk '{print $2}')"; ok "Hugging Face login: $hf_name" ;;
        *) bad "Hugging Face login (${who:-no answer})" "make launch-gen, then: hf auth login" ;;
    esac
    if [ -n "${WANDB_API_KEY:-}" ] || grep -q "api.wandb.ai" "$HOME/.netrc" 2>/dev/null; then
        ok "Weights & Biases login"
    else
        bad "Weights & Biases login" "make launch-gen, then: wandb login"
    fi
fi
hf_name="${hf_name:-}"
if [ -z "${HF_USER:-}" ]; then
    check "HF_USER is not set in this terminal" "echo 'export HF_USER=${hf_name:-<your Hugging Face name>}' >> ~/.bashrc && source ~/.bashrc"
elif [ -n "$hf_name" ] && [ "$HF_USER" != "$hf_name" ]; then
    bad "HF_USER is '$HF_USER' but your Hugging Face name is '$hf_name'" \
        "sed -i '/HF_USER=/d' ~/.bashrc && echo 'export HF_USER=$hf_name' >> ~/.bashrc && source ~/.bashrc"
else
    ok "HF_USER=$HF_USER"
fi

# ---------------------------------------------------------------------------
title "5. Simulator environment (.venv-sim: recording and testing)"

SIM=.venv-sim/bin/python
if [ ! -x "$SIM" ]; then
    bad "No .venv-sim" "conda deactivate, then: make install-sim   (downloads about 20 GB)"
else
    ok "$($SIM --version)"
    pycheck "$SIM" <<'EOF'
import re
from importlib.metadata import version, PackageNotFoundError
def ok(m): print(f"  OK       {m}")
def bad(m, fix=None):
    print(f"  MISSING  {m}")
    if fix: print(f"           fix: {fix}")
def norm(n): return re.sub(r"[-_.]+", "-", n).lower()
def same(have, want):
    # A pin like 0.10.0 also accepts a build like 0.10.0+cu128, as pip and uv do.
    if "+" not in want:
        have = have.split("+")[0]
    return norm(have) == norm(want)

# Read every pinned package from requirements-sim.txt.
pins = {}
for line in open("requirements-sim.txt"):
    line = line.split("#")[0].strip()
    m = re.match(r"^([A-Za-z0-9_.\-]+)\s*==\s*([^\s;]+)", line)
    if m:
        pins[m.group(1)] = m.group(2)
    elif line.startswith("leisaac @"):
        pins["leisaac"] = None  # installed from GitHub, no version number to compare

def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None

# The main packages one by one (isaaclab and simulator come from this repository).
main = ["isaacsim", "isaaclab", "isaaclab_tasks", "simulator", "leisaac", "lerobot", "torch", "torchvision", "numpy", "av"]
for name in main:
    have, want = installed(name), pins.get(name)
    if have is None:
        bad(f"{name} is not installed", "conda deactivate, then: make install-sim")
    elif want and not same(have, want):
        bad(f"{name} {have} is the wrong version (should be {want})", "conda deactivate, then: make install-sim")
    else:
        ok(f"{name} {have}")

# All the other pinned packages together.
others = [n for n in pins if n not in main]
wrong = [f"{n} (not installed)" if installed(n) is None else f"{n} {installed(n)} (should be {pins[n]})"
         for n in others if installed(n) is None or (pins[n] and not same(installed(n), pins[n]))]
if wrong:
    bad(f"{len(wrong)} of the other {len(others)} pinned packages are missing or wrong", "conda deactivate, then: make install-sim")
    for item in wrong[:10]:
        print(f"             {item}")
    if len(wrong) > 10:
        print(f"             ... and {len(wrong) - 10} more")
else:
    ok(f"All other {len(others)} pinned packages match requirements-sim.txt")
try:
    import torch
    if torch.cuda.is_available():
        ok("torch in the simulator environment sees the GPU")
    else:
        bad("torch in the simulator environment cannot see the GPU", "check nvidia-smi")
except Exception as e:
    bad(f"import torch: {e}", "make install-sim")
EOF
fi

# ---------------------------------------------------------------------------
if [ "$run_sim" = yes ] && [ -x "$SIM" ]; then
    title "6. Start Isaac Sim once (the repository's own check)"
    echo "  Starting Isaac Sim with the cup stacking test scene. The first start"
    echo "  builds shaders and can take 5 to 10 minutes. Log: check_env_sim.log"
    (
        # shellcheck disable=SC1091
        source scripts/sim_env.sh >/dev/null
        python tests/sim/check_control_alignment.py --headless --enable_cameras \
            --task eval/cup_stacking_eval.py
    ) > check_env_sim.log 2>&1
    result=$?
    grep -E '^(PASS|FAIL) ' check_env_sim.log | sed 's/^/  /'
    if [ "$result" = "0" ] && grep -q '^PASS ' check_env_sim.log; then
        ok "Isaac Sim starts, loads the cup stacking scene and runs the robot"
    else
        bad "Isaac Sim check failed (exit code $result)" "read the end of check_env_sim.log: tail -n 40 check_env_sim.log"
    fi
elif [ "$run_sim" = no ]; then
    printf '\n  (Isaac Sim was not started. Run "bash tools/check_env.sh --sim" for the full check.)\n'
fi

# ---------------------------------------------------------------------------
printf '\n== Result ==\n'
if [ "$problems" = "0" ]; then
    echo "  Nothing missing. $notes thing(s) marked CHECK; read them above."
else
    echo "  $problems thing(s) MISSING and $notes marked CHECK. Fix the MISSING ones first, then run this again."
fi
[ "$problems" = "0" ]
