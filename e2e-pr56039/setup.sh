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

# Fail before the long install if this machine cannot run the check at all.
driver_cuda="$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
if [ -z "$driver_cuda" ] || [ "${driver_cuda%%.*}" -lt 13 ]; then
  echo "FATAL: the host driver supports CUDA '${driver_cuda:-unknown}', but sglang main needs CUDA 13."
  echo "Terminate this pod and deploy one with Additional filters > CUDA Versions = 13.0."
  exit 2
fi
free_gb="$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')"
if [ "$free_gb" -lt "${MIN_FREE_GB:-40}" ]; then
  echo "FATAL: only ${free_gb}GB free under $WORK; about 40GB is needed."
  echo "Raise Container Disk to 100GB (Edit Pod), or re-run with WORK=/workspace/pr56039 if that disk is larger."
  exit 3
fi

step "system packages"
if [ ! -f "$WORK/.apt_done" ]; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    build-essential cmake perl pkg-config libssl-dev git curl ca-certificates \
    libnuma1 libnuma-dev tmux jq >/dev/null
  touch "$WORK/.apt_done"
fi

step "CUDA toolkit (nvcc)"
# sshd sessions do not inherit the image's PATH, so look in the usual places first.
find_cuda_home() {
  local candidate
  if command -v nvcc >/dev/null 2>&1; then
    dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")"; return 0
  fi
  for candidate in /usr/local/cuda /usr/local/cuda-13*; do
    if [ -x "$candidate/bin/nvcc" ]; then echo "$candidate"; return 0; fi
  done
  return 1
}
if ! CUDA_HOME="$(find_cuda_home)"; then
  echo "nvcc not found in the image; installing cuda-toolkit-13-0 from NVIDIA's apt repository"
  . /etc/os-release
  repo="ubuntu${VERSION_ID//./}/$(uname -m)"
  if ! apt-cache show cuda-toolkit-13-0 >/dev/null 2>&1; then
    curl -fsSL -o /tmp/cuda-keyring.deb \
      "https://developer.download.nvidia.com/compute/cuda/repos/$repo/cuda-keyring_1.1-1_all.deb"
    dpkg -i /tmp/cuda-keyring.deb
    apt-get update -qq
  fi
  apt-get install -y -qq --no-install-recommends cuda-toolkit-13-0 >/dev/null
  CUDA_HOME="$(find_cuda_home)"
fi
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version | tail -1
cat > "$WORK/env.sh" <<ENV
export CUDA_HOME="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:\$PATH"
ENV
# Other ssh sessions on this pod (the kernel build) need the same PATH.
cp "$WORK/env.sh" /etc/profile.d/cuda-home.sh 2>/dev/null || true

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
