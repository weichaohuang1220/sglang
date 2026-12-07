#!/usr/bin/env bash
# GPU verification for sgl-project/sglang PR #56040 (fixes #54057).
#
# Builds the sgl-kernel CUDA wheel twice from the PR branch, with one build dir:
#   1. with csrc/elementwise/activation.cu as it is on upstream main (pre-fix)
#   2. with the PR's activation.cu (incremental rebuild)
# and after each build calls the three activation ops on a [8, 0] input, each in
# a fresh process. Expected: exit 136 (SIGFPE) before the fix, exit 0 after.
# Then runs the wheel's own tests/test_activation.py on the patched build.
#
# To fit a small machine the build is reduced (REDUCED_BUILD=0 turns this off):
# only the common_ops library that sgl_kernel loads on this GPU is built, and
# device code is generated for this GPU's architecture only. That is a scratch
# edit of CMakeLists.txt in the work dir, not part of the PR; activation.cu is
# compiled with the project's own flags otherwise.
#
# Needs: an NVIDIA GPU, a CUDA *devel* toolkit (nvcc) of the same major version
# as the torch 2.15.0 wheel that pip can install, git, and network access to
# github.com and PyPI. Everything goes into its own directory and virtualenv;
# nothing is installed into the system Python.
#
# Usage:  nohup bash verify_cuda.sh > verify_cuda.out 2>&1 &
#         tail -f verify_cuda.out          # progress
#         cat <workdir>/SUMMARY.txt        # final result
#
# Optional env: WORKDIR, NVCC_THREADS, CU_TAG (e.g. cu130),
#   JOBS_SEQ       parallel compile jobs to try in turn (e.g. "5 2 1"); the next,
#                  smaller one is used when compilers get killed for memory,
#   FRESH=1        delete the source checkout and old logs first,
#   WAIT_FOR_FILE  another job's done marker: do not start compiling until it exists,
#   WAIT_FOR_PROC  pgrep -f regex of another job: do not start compiling while it matches,
#   GO_FILE        (default <workdir>/GO) touch it to skip that wait,
#   LOW_PRIORITY=0 keep normal CPU priority (default: nice 19, to share the machine).
# Environment checks, the virtualenv and the source checkout run right away; only
# the builds and the GPU tests wait for the other job.
# The body is one function so bash has parsed all of it before running any of it:
# re-downloading this file over a running copy cannot change that copy.
main() {
set -uo pipefail
[ "${LOW_PRIORITY:-1}" = "1" ] && renice -n 19 $$ >/dev/null 2>&1

FORK_URL="${FORK_URL:-https://github.com/weichaohuang1220/sglang.git}"
BRANCH="${BRANCH:-claude/project-thread-jq6xxo}"
MIN_FREE_GB=30
free_gb() { df -Pk "$1" 2>/dev/null | awk 'NR == 2 {print int($4 / 1048576)}'; }
if [ -z "${WORKDIR:-}" ]; then
  # A RunPod /workspace volume can be small; take the first location with enough room.
  WORKDIR="$HOME/pr56040"
  for base in /workspace "$HOME" /tmp; do
    if [ -d "$base" ] && [ "$(free_gb "$base")" -ge "$MIN_FREE_GB" ]; then WORKDIR="$base/pr56040"; break; fi
  done
fi
TORCH_VERSION="${TORCH_VERSION:-2.15.0}"
ACT_CU="python/sglang/kernels/aot/csrc/elementwise/activation.cu"
OPS="silu_and_mul gelu_tanh_and_mul gelu_and_mul"

mkdir -p "$WORKDIR"
# One run per work dir: a second copy would compile into the same build dir.
exec 9> "$WORKDIR/.lock"
if command -v flock >/dev/null && ! flock -n 9; then
  echo "[verify] another run holds $WORKDIR/.lock; this copy exits and leaves it alone"
  exit 0
fi
if [ "${FRESH:-0}" = "1" ]; then
  rm -rf "$WORKDIR/sglang" "$WORKDIR"/build_*.log* "$WORKDIR"/repro_*.log "$WORKDIR/pytest_after.log"
fi
SUMMARY="$WORKDIR/SUMMARY.txt"
: > "$SUMMARY"
say() { echo "[verify] $*"; }
note() { echo "$*" | tee -a "$SUMMARY"; }
die() { note "FAILED: $*"; exit 1; }
GO_FILE="${GO_FILE:-$WORKDIR/GO}"
# Keep uv's cache on the same disk as the venv so packages are hard-linked, not copied.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORKDIR/uv-cache}"
say "workdir=$WORKDIR free=$(free_gb "$WORKDIR")G"
[ "$(free_gb "$WORKDIR")" -ge "$MIN_FREE_GB" ] || [ -x "$WORKDIR/venv/bin/python" ] \
  || die "only $(free_gb "$WORKDIR")G free in $WORKDIR, need ${MIN_FREE_GB}G; set WORKDIR to a bigger disk"

# ---------- 0. environment ----------
say "environment"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this machine has no NVIDIA GPU runtime"
command -v git >/dev/null || die "git not found"
find_nvcc() {
  # sshd sessions do not inherit the image's PATH, so look in the usual places too.
  local c
  if [ -r /etc/profile.d/cuda-home.sh ]; then set +u; . /etc/profile.d/cuda-home.sh 2>/dev/null; set -u; fi
  if command -v nvcc >/dev/null 2>&1; then command -v nvcc; return 0; fi
  for c in "${CUDA_HOME:-/nonexistent}/bin/nvcc" /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
    if [ -x "$c" ]; then echo "$c"; return 0; fi
  done
  return 1
}
# Another job on this machine may still be installing the toolkit: wait for it before giving up.
NVCC_BIN=""; waited=0
until NVCC_BIN=$(find_nvcc); do
  [ "$waited" -ge "$(( ${NVCC_WAIT_MIN:-25} * 60 ))" ] && break
  [ $((waited % 300)) -eq 0 ] && say "nvcc not found yet, waiting (${waited}s)"
  sleep 15; waited=$((waited + 15))
done
[ -n "$NVCC_BIN" ] || die "nvcc not found: the image needs a CUDA devel toolkit (e.g. apt-get install cuda-toolkit-13-0)"
export PATH="$(dirname "$NVCC_BIN"):$PATH"

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
NVCC_VER=$(nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' | head -1)
NVCC_MAJOR=${NVCC_VER%%.*}
CUDA_HOME_DIR=$(dirname "$(dirname "$(command -v nvcc)")")

# RunPod-style containers report the host's cores; use the cgroup limits instead.
cpu_limit() {
  local q p
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r q p < /sys/fs/cgroup/cpu.max
    if [ "$q" != "max" ]; then echo $(( (q + p - 1) / p )); return; fi
  elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    if [ "$q" -gt 0 ]; then echo $(( (q + p - 1) / p )); return; fi
  fi
  nproc
}
mem_limit_gb() {
  local m total
  total=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
  for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
    if [ -r "$f" ]; then
      m=$(cat "$f")
      if [ "$m" != "max" ] && [ "$((m / 1073741824))" -lt "$total" ]; then echo $((m / 1073741824)); return; fi
    fi
  done
  echo "$total"
}
CPUS=$(cpu_limit); MEM_GB=$(mem_limit_gb)
# One CUTLASS-heavy translation unit can take around 10 GB per compiler process.
J1=$(( MEM_GB / 10 ))
[ "$J1" -gt "$CPUS" ] && J1=$CPUS
[ "$J1" -gt 8 ] && J1=8
[ "$J1" -lt 1 ] && J1=1
J2=$(( J1 / 2 )); [ "$J2" -lt 1 ] && J2=1
JOBS_SEQ="${JOBS_SEQ:-$(printf '%s\n' "$J1" "$J2" 1 | awk '!seen[$0]++' | tr '\n' ' ')}"
NVCC_THREADS=${NVCC_THREADS:-1}
say "GPU=$GPU_NAME driver=$DRIVER nvcc=$NVCC_VER cuda_home=$CUDA_HOME_DIR cpus=$CPUS mem=${MEM_GB}G jobs_seq=$JOBS_SEQ nvcc_threads=$NVCC_THREADS"

# ---------- 1. isolated Python 3.11 env ----------
say "python environment"
if ! command -v uv >/dev/null; then
  python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --break-system-packages uv 2>/dev/null \
    || { curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"; }
fi
hash -r
# Resolve before activating the venv: the venv's python has no uv module.
if command -v uv >/dev/null; then UV="$(command -v uv)"; else UV="$(command -v python3) -m uv"; fi
$UV --version >/dev/null 2>&1 || die "could not install uv"
[ -x "$WORKDIR/venv/bin/python" ] || $UV venv --python 3.11 "$WORKDIR/venv" || die "could not create the Python 3.11 virtualenv"
# shellcheck disable=SC1091
source "$WORKDIR/venv/bin/activate"

if ! python -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('$TORCH_VERSION') else 1)" 2>/dev/null; then
  CU_TAG="${CU_TAG:-cu${NVCC_VER/./}}"
  $UV pip install "torch==$TORCH_VERSION" --index-url "https://download.pytorch.org/whl/$CU_TAG" \
    || $UV pip install "torch==$TORCH_VERSION" \
    || die "could not install torch==$TORCH_VERSION"
fi
$UV pip install -q "cmake>=3.31,<4" ninja scikit-build-core wheel numpy pytest || die "could not install the build tools"

TORCH_INFO=$(python - <<'PY'
import torch
ok = torch.cuda.is_available()
print(torch.__version__, torch.version.cuda, ok)
PY
) || die "torch does not import"
read -r TORCH_VER TORCH_CUDA TORCH_GPU_OK <<< "$TORCH_INFO"
say "torch=$TORCH_VER torch_cuda=$TORCH_CUDA cuda_available=$TORCH_GPU_OK"
[ "$TORCH_GPU_OK" = "True" ] || die "torch $TORCH_VER (CUDA $TORCH_CUDA) cannot use the GPU with driver $DRIVER"
[ "${TORCH_CUDA%%.*}" = "$NVCC_MAJOR" ] || die "CUDA major mismatch: nvcc $NVCC_VER vs torch built for CUDA $TORCH_CUDA; pick an image whose toolkit matches"
GPU_CAP=$(python -c "import torch; p = torch.cuda.get_device_properties(0); print(p.major * 10 + p.minor)") \
  || die "could not read the GPU's compute capability"
# sgl_kernel loads sm90/common_ops on compute capability 90 and sm100/common_ops on every other GPU.
if [ "$GPU_CAP" = "90" ]; then OPS_DIR=sm90; else OPS_DIR=sm100; fi
BUILD_TARGET="common_ops_${OPS_DIR}_build"
say "compute capability=$GPU_CAP, sgl_kernel will load $OPS_DIR/common_ops"

# ---------- 2. sources ----------
say "sources"
if [ ! -d "$WORKDIR/sglang/.git" ]; then
  git clone --depth 2 -b "$BRANCH" "$FORK_URL" "$WORKDIR/sglang" || die "git clone failed"
fi
cd "$WORKDIR/sglang" || die "no source dir"
git checkout -q "$BRANCH" -- "$ACT_CU"
PR_SHA=$(git rev-parse --short HEAD); BASE_SHA=$(git rev-parse --short HEAD~1)
git diff --quiet HEAD~1 HEAD -- "$ACT_CU" && die "HEAD~1 and HEAD have the same activation.cu; wrong branch?"
cd python/sglang/kernels/aot || die "no aot dir"

BUILD_NOTE="build: full wheel, project flags unchanged"
TARGET_ARGS=()
git checkout -q HEAD -- CMakeLists.txt
if [ "${REDUCED_BUILD:-1}" = "1" ]; then
  GENCODE_NOTE=$(python - "$GPU_CAP" "$BUILD_TARGET" <<'PY'
import re
import sys

cap, target = sys.argv[1], sys.argv[2]
lines = open("CMakeLists.txt").read().split("\n")
keep = f'-gencode=arch=compute_{cap},code=sm_{cap}"'
has_keep = any(keep in line for line in lines)
out, optional = [], 0
for line in lines:
    if has_keep and "-gencode=arch=" in line and keep not in line:
        continue
    m = re.match(r"^install\(TARGETS (\w+) LIBRARY DESTINATION ([^)]*)\)\s*$", line)
    if m and m.group(1) != target:
        line = f"install(TARGETS {m.group(1)} LIBRARY DESTINATION {m.group(2)} OPTIONAL)"
        optional += 1
    out.append(line)
if optional != 2 or not any(f"install(TARGETS {target} " in line for line in out):
    sys.exit("unexpected install rules in CMakeLists.txt")
open("CMakeLists.txt", "w").write("\n".join(out))
print(f"device code for sm_{cap} only" if has_keep else "gencode list unchanged")
PY
  ) || die "could not prepare the reduced build"
  git diff -- CMakeLists.txt > "$WORKDIR/cmake_scratch.diff"
  TARGET_ARGS=("-Cbuild.targets=$BUILD_TARGET")
  BUILD_NOTE="build: reduced to fit ${MEM_GB}G of RAM: only $BUILD_TARGET (the library sgl_kernel loads on compute capability $GPU_CAP), $GENCODE_NOTE; scratch edit of CMakeLists.txt, not part of the PR"
fi

cat > "$WORKDIR/repro.py" <<'PY'
import sys

import sgl_kernel
import torch

torch.cuda.init()
x = torch.randn(8, 0, dtype=torch.float16, device="cuda")
y = getattr(sgl_kernel, sys.argv[1])(x)
torch.cuda.synchronize()
print(sys.argv[1], "returned", tuple(y.shape), y.dtype)
PY

export CMAKE_ARGS="-DSGL_KERNEL_COMPILE_THREADS=$NVCC_THREADS"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export LIBRARY_PATH="$CUDA_HOME_DIR/lib64:$CUDA_HOME_DIR/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
if [ -d "$CUDA_HOME_DIR/include/cccl" ]; then
  export CPLUS_INCLUDE_PATH="$CUDA_HOME_DIR/include/cccl${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
  export C_INCLUDE_PATH="$CUDA_HOME_DIR/include/cccl${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
fi

build_and_install() {  # $1 = label
  local log="$WORKDIR/build_$1.log" t0=$SECONDS j ok=0 tried=""
  : > "$log"
  for j in $JOBS_SEQ; do
    say "building ($1) with $j parallel jobs, log: $log"
    tried="$tried $j"
    rm -rf dist
    # -k0: finish every object that can be built, so a retry only repeats the failed ones.
    if CMAKE_BUILD_PARALLEL_LEVEL=$j $UV build --wheel -Cbuild-dir=build "${TARGET_ARGS[@]}" -Cbuild.tool-args=-k0 . --no-build-isolation > "$log.attempt" 2>&1; then ok=1; fi
    { echo "===== attempt with $j parallel jobs ====="; cat "$log.attempt"; } >> "$log"
    [ "$ok" = "1" ] && break
    # Only a compiler killed for memory is worth another try with fewer jobs.
    grep -qE "^Killed|died due to signal 9" "$log.attempt" || break
    say "compiler processes were killed for memory with $j jobs"
  done
  if [ "$ok" != "1" ]; then
    grep -nE "FAILED:|[Ee]rror|Killed" "$log.attempt" | grep -v "warning" | cut -c1-300 | head -30
    die "build ($1) failed (parallel jobs tried:$tried), see $log"
  fi
  $UV pip install dist/*.whl --force-reinstall --no-deps >> "$log" 2>&1 || die "wheel install ($1) failed"
  say "build ($1) took $(( (SECONDS - t0) / 60 )) min"
  echo "build_$1: $(( (SECONDS - t0) / 60 )) min (parallel jobs tried:$tried)" >> "$SUMMARY"
}
wait_for_other_job() {
  # Compiling takes every core; let the other job on this machine finish first.
  local t0=$SECONDS max=$(( ${WAIT_MAX_MIN:-240} * 60 )) quiet=0 why=""
  [ -n "${WAIT_FOR_FILE:-}${WAIT_FOR_PROC:-}" ] || return 0
  while [ -z "$why" ]; do
    if [ -e "$GO_FILE" ]; then why="go file present"; break; fi
    if [ $((SECONDS - t0)) -ge "$max" ]; then why="gave up waiting after ${WAIT_MAX_MIN:-240} min"; break; fi
    if [ -n "${WAIT_FOR_FILE:-}" ] && [ ! -e "$WAIT_FOR_FILE" ]; then quiet=0
    elif [ -n "${WAIT_FOR_PROC:-}" ] && pgrep -f -- "$WAIT_FOR_PROC" >/dev/null; then quiet=0
    else quiet=$((quiet + 1)); fi
    if [ "$quiet" -ge 2 ]; then why="other job finished"; break; fi
    [ $(( (SECONDS - t0) % 300 )) -lt 30 ] && say "waiting for the other job; touch $GO_FILE to start now"
    sleep 30
  done
  say "starting builds: $why"
  echo "waited $(( (SECONDS - t0) / 60 )) min before building ($why)" >> "$SUMMARY"
}
wait_for_gpu() {
  # Stay off the GPU while something else holds its memory.
  local t0=$SECONDS used
  while [ $((SECONDS - t0)) -lt $(( ${WAIT_MAX_MIN:-240} * 60 )) ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "${used:-0}" -lt "${GPU_IDLE_MIB:-3000}" ] && break
    [ $(( (SECONDS - t0) % 300 )) -lt 30 ] && say "GPU busy (${used} MiB in use), waiting"
    sleep 30
  done
  [ $((SECONDS - t0)) -ge 60 ] && echo "waited $(( (SECONDS - t0) / 60 )) min for the GPU to be free" >> "$SUMMARY"
  return 0
}
run_repro() {  # $1 = label
  local op rc
  for op in $OPS; do
    (cd "$WORKDIR" && python repro.py "$op" > "$WORKDIR/repro_$1_$op.log" 2>&1); rc=$?
    note "$1: sgl_kernel.$op(torch.randn(8, 0, dtype=float16, device=cuda)) -> exit $rc  $(grep -m1 returned "$WORKDIR/repro_$1_$op.log" || true)"
  done
}

note "== sglang PR #56040 GPU verification =="
note "GPU: $GPU_NAME | driver $DRIVER | CUDA toolkit $NVCC_VER | torch $TORCH_VER | python $(python -V 2>&1 | cut -d' ' -f2)"
note "base commit $BASE_SHA (pre-fix activation.cu), PR commit $PR_SHA"
note "$BUILD_NOTE"

say "preparation finished"
wait_for_other_job

# ---------- 3. pre-fix build ----------
git checkout -q HEAD~1 -- "$WORKDIR/sglang/$ACT_CU"
grep -q "numel() == 0" "$WORKDIR/sglang/$ACT_CU" && die "pre-fix source already has the guard"
build_and_install before
wait_for_gpu
note "sgl_kernel $(cd "$WORKDIR" && python -c 'import sgl_kernel; print(sgl_kernel.__version__, "loaded", sgl_kernel.common_ops.__file__)' 2>/dev/null | tail -n 1)"
run_repro before

# ---------- 4. patched build ----------
git checkout -q HEAD -- "$WORKDIR/sglang/$ACT_CU"
grep -q "numel() == 0" "$WORKDIR/sglang/$ACT_CU" || die "patched source lacks the guard"
build_and_install after
wait_for_gpu
run_repro after

# ---------- 5. wheel tests on the patched build ----------
say "pytest tests/test_activation.py"
# --noconftest: tests/conftest.py imports the sglang package, which is not installed in this env.
python -m pytest tests/test_activation.py --noconftest -q -p no:cacheprovider > "$WORKDIR/pytest_after.log" 2>&1; rc=$?
note "after: pytest tests/test_activation.py --noconftest -> exit $rc | $(tail -1 "$WORKDIR/pytest_after.log")"
python -m pytest tests/test_activation.py --noconftest -q -p no:cacheprovider -k zero_size -v 2>&1 | grep -E "PASSED|FAILED|ERROR" | tee -a "$SUMMARY"

note "== done =="
say "summary written to $SUMMARY"
}
main "$@"
