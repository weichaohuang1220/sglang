#!/usr/bin/env bash
# One-time environment setup for the PR #56039 end-to-end check.
# Safe to re-run: finished steps are skipped.
set -euo pipefail

WORK="${WORK:-/root/pr56039}"
FORK_URL="${FORK_URL:-https://github.com/weichaohuang1220/sglang.git}"
PR_BRANCH="${PR_BRANCH:-fix/request-logger-no-mutation}"
MODEL="${MODEL:-Qwen/Qwen3-VL-2B-Instruct}"

mkdir -p "$WORK"/{logs,results,hf}
cd "$WORK"
export HF_HOME="$WORK/hf"
export UV_CACHE_DIR="$WORK/uv-cache"
export DEBIAN_FRONTEND=noninteractive

step() { echo; echo "=== [$(date -u +%H:%M:%S)] $* ==="; }

step "machine"
nvidia-smi
(nvcc --version || echo "nvcc: NOT FOUND") 2>&1 | tail -2
nproc; free -g | head -2; df -h "$WORK" | tail -1

step "system packages"
if [ ! -f "$WORK/.apt_done" ]; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    build-essential cmake perl pkg-config libssl-dev git curl ca-certificates \
    libnuma1 libnuma-dev ffmpeg tmux jq >/dev/null
  touch "$WORK/.apt_done"
fi

step "uv and rust"
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal
fi
uv --version; cargo --version

step "source"
if [ ! -d "$WORK/sglang/.git" ]; then
  git clone --quiet "$FORK_URL" "$WORK/sglang"
fi
cd "$WORK/sglang"
git fetch --quiet origin "$PR_BRANCH"
PR_SHA="$(git rev-parse FETCH_HEAD)"
BASE_SHA="$(git rev-parse FETCH_HEAD^)"
echo "PR_SHA=$PR_SHA" > "$WORK/commits.env"
echo "BASE_SHA=$BASE_SHA" >> "$WORK/commits.env"
cat "$WORK/commits.env"
echo "files changed by the PR commit:"
git diff --stat "$BASE_SHA" "$PR_SHA" | cat
git checkout --quiet --detach "$PR_SHA"

step "python environment (editable install from source)"
if [ ! -x "$WORK/venv/bin/python" ]; then
  uv venv --python 3.12 --managed-python "$WORK/venv"
fi
# shellcheck disable=SC1091
source "$WORK/venv/bin/activate"
if [ ! -f "$WORK/.install_done" ]; then
  uv pip install --prerelease=allow -e "python"
  touch "$WORK/.install_done"
fi
python - <<'PY'
import sglang, torch, transformers
print("sglang", sglang.__version__, "from", sglang.__file__)
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("transformers", transformers.__version__)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY

step "model download: $MODEL"
python - <<PY
from huggingface_hub import snapshot_download
path = snapshot_download("$MODEL")
print("model at", path)
PY
du -sh "$HF_HOME" | cat

step "setup done"
