#!/usr/bin/env bash
# One-shot GPU check for PR 57404 v3 (shrink an input-logprob chunk once at
# start-up when it does not fit): set up the pod, then run driver.py.
# Safe to start twice: a second copy exits on the lock, and finished
# setup steps and finished driver steps are skipped on a restart.
set -uo pipefail

main() {
  export WORK="${WORK:-/root/e2e57404}"
  export FIX_SHA="${FIX_SHA:-8f70570770a3eedeb6cebd1c561ae279f2c82a68}"
  # The main commit merged into the PR branch: main and fix differ only by the PR.
  export MAIN_SHA="${MAIN_SHA:-7aa3c2d6172447a818a4b1d23b9db3888baaa335}"
  local fork_url="${FORK_URL:-https://github.com/weichaohuang1220/sglang.git}"
  local scripts
  scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

  mkdir -p "$WORK"/{logs,results,hf}
  exec 9> "$WORK/.lock"
  if ! flock -n 9; then
    echo "another copy is already running (lock $WORK/.lock); this one exits"
    exit 0
  fi
  cd "$WORK"
  export HF_HOME="$WORK/hf"
  export UV_CACHE_DIR="$WORK/uv-cache"
  export DEBIAN_FRONTEND=noninteractive
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

  step "machine"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  local n_gpu driver_cuda free_gb shm_mb
  n_gpu="$(nvidia-smi -L | wc -l)"
  driver_cuda="$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
  free_gb="$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')"
  shm_mb="$(df -BM --output=size /dev/shm | tail -1 | tr -dc '0-9')"
  echo "gpus=$n_gpu driver_cuda=$driver_cuda free_disk=${free_gb}G shm=${shm_mb}M"
  echo "cgroup memory limit: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)"
  if [ -z "$driver_cuda" ] || [ "${driver_cuda%%.*}" -lt 13 ]; then
    echo "FATAL: the driver supports CUDA '${driver_cuda:-unknown}'; sglang main needs CUDA 13."
    echo "Terminate this pod and deploy one with the CUDA 13.0 filter."
    exit 2
  fi
  if [ "$free_gb" -lt "${MIN_FREE_GB:-50}" ]; then
    echo "FATAL: only ${free_gb}G free under $WORK; about 50G is needed (set Container Disk to 100 GB)."
    exit 3
  fi
  if [ "$n_gpu" -lt 2 ]; then
    echo "WARNING: $n_gpu GPU visible; the TP2 steps will be skipped."
  fi
  : > "$WORK/env.sh"
  if [ "${shm_mb:-0}" -lt 1024 ]; then
    echo "/dev/shm is ${shm_mb}M; NCCL shared-memory transport disabled"
    echo "export NCCL_SHM_DISABLE=1" >> "$WORK/env.sh"
  fi

  step "system packages"
  if [ ! -f "$WORK/.apt_done" ]; then
    apt-get update -qq
    if apt-get install -y -qq --no-install-recommends \
      build-essential cmake perl pkg-config libssl-dev git curl ca-certificates \
      libnuma1 libnuma-dev jq > /dev/null; then
      touch "$WORK/.apt_done"
    else
      echo "WARNING: apt-get install failed; continuing with what the image has"
    fi
  fi

  step "CUDA toolkit"
  local cuda_home=""
  for c in "${CUDA_HOME:-/nonexistent}" /usr/local/cuda-13.0 /usr/local/cuda /usr/local/cuda-13*; do
    if [ -x "$c/bin/nvcc" ]; then cuda_home="$c"; break; fi
  done
  if [ -z "$cuda_home" ]; then
    echo "FATAL: no nvcc under /usr/local/cuda*; use the 'PyTorch 2.15.0 / CUDA 13.0.0' template."
    exit 2
  fi
  {
    echo "export CUDA_HOME=$cuda_home"
    echo "export PATH=$cuda_home/bin:\$HOME/.local/bin:\$HOME/.cargo/bin:\$PATH"
  } >> "$WORK/env.sh"
  # shellcheck disable=SC1091
  source "$WORK/env.sh"
  nvcc --version | tail -1

  step "uv and rust"
  if ! command -v uv > /dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  if ! command -v cargo > /dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal
  fi
  uv --version
  cargo --version

  step "source: fix $FIX_SHA, main $MAIN_SHA"
  # Full clone: the version lookup of the editable install reads the tags.
  if [ ! -f "$WORK/.clone_done" ]; then
    rm -rf "$WORK/sglang"
    git clone --quiet "$fork_url" "$WORK/sglang" || { echo "FATAL: git clone failed"; exit 2; }
    touch "$WORK/.clone_done"
  fi
  for sha in "$FIX_SHA" "$MAIN_SHA"; do
    git -C "$WORK/sglang" cat-file -e "$sha^{commit}" 2> /dev/null \
      || git -C "$WORK/sglang" fetch -q origin "$sha" \
      || { echo "FATAL: cannot fetch $sha"; exit 2; }
  done
  if ! git -C "$WORK/sglang" merge-base --is-ancestor "$MAIN_SHA" "$FIX_SHA"; then
    echo "FATAL: $MAIN_SHA is not an ancestor of $FIX_SHA"
    exit 2
  fi
  git -C "$WORK/sglang" diff --stat "$MAIN_SHA" "$FIX_SHA" | cat
  git -C "$WORK/sglang" checkout -q --detach "$FIX_SHA"

  step "python environment (editable install, about 10 minutes the first time)"
  if [ ! -x "$WORK/venv/bin/python" ]; then
    uv venv --python 3.12 --managed-python "$WORK/venv"
  fi
  # shellcheck disable=SC1091
  source "$WORK/venv/bin/activate"
  if [ ! -f "$WORK/.install_done" ]; then
    (cd "$WORK/sglang" && uv pip install --prerelease=allow -e python "peft>=0.18.0" pytest) \
      || { echo "FATAL: install failed"; exit 2; }
    touch "$WORK/.install_done"
  fi
  python - << 'PY' || { echo "FATAL: torch does not see the GPUs"; exit 2; }
import importlib.metadata as m
import torch


def v(name):
    try:
        return m.version(name)
    except Exception:
        return "-"


print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
print(*[f"{n} {v(n)}" for n in ("transformers", "sglang", "flashinfer-python", "sglang-kernel", "triton", "peft")])
import os
assert os.environ.get("E2E_DRY_RUN") == "1" or torch.cuda.device_count() >= 1
PY

  step "models"
  if [ ! -f "$WORK/.models_done" ]; then
    python - << 'PY' || { echo "FATAL: model download failed"; exit 2; }
from huggingface_hub import snapshot_download
for repo in ("Qwen/Qwen3.5-4B", "Qwen/Qwen2.5-0.5B-Instruct"):
    print(repo, snapshot_download(repo, ignore_patterns=["*.bin", "*.gguf", "*.onnx", "*.h5", "*.msgpack", "onnx/*"]))
PY
    touch "$WORK/.models_done"
  fi
  du -sh "$HF_HOME" | cat

  step "NCCL check across two GPUs"
  if [ "$n_gpu" -ge 2 ] && [ ! -f "$WORK/.nccl_done" ]; then
    : > "$WORK/nccl.env"
    if ! nccl_check; then
      echo "NCCL all_reduce failed; retrying with NCCL_P2P_DISABLE=1"
      if NCCL_P2P_DISABLE=1 nccl_check; then
        echo "export NCCL_P2P_DISABLE=1" > "$WORK/nccl.env"
      else
        echo "WARNING: NCCL all_reduce still fails; the TP2 steps will likely fail"
      fi
    fi
    touch "$WORK/.nccl_done"
  fi
  # shellcheck disable=SC1091
  [ -f "$WORK/nccl.env" ] && source "$WORK/nccl.env"
  cat "$WORK/env.sh" "$WORK/nccl.env" 2> /dev/null

  step "driver"
  python "$scripts/driver.py" all
  step "done: $WORK/results/SUMMARY.md and $WORK/results.tgz"
  cat "$WORK/results/SUMMARY.md"
}

step() { echo; echo "=== [$(date -u +%H:%M:%S) UTC] $* ==="; }

nccl_check() {
  # A file, not stdin: spawned workers must be able to import the script.
  cat > "$WORK/nccl_check.py" << 'PY'
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def work(rank):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, timeout=timedelta(seconds=60))
    t = torch.full((1 << 20,), float(rank + 1), device="cuda")
    dist.all_reduce(t)
    assert t[0].item() == 3.0, t[0].item()
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(work, nprocs=2)
    print("NCCL all_reduce across 2 GPUs: ok")
PY
  timeout 180 python "$WORK/nccl_check.py"
}

main "$@"
