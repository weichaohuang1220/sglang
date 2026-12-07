#!/usr/bin/env bash
# End-to-end A/B for sgl-project/sglang PR #56051 (issue #56048):
# --offload-group-size on a model that declares no offload submodules (Qwen2).
#
# Reuses the environment built for PR #56039 under /root/pr56039 (virtualenv,
# clone, HF cache) and writes only under /root/pr56051.
# Safe to re-run: cells that already have a result file are skipped.
set -uo pipefail

ENVDIR="${ENVDIR:-/root/pr56039}"
WORK="${WORK:-/root/pr56051}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
PORT="${PORT:-30051}"
PR_BRANCH="${PR_BRANCH:-fix/offloader-v2-missing-accessor}"
BASE_SHA="${BASE_SHA:-3444d7b4731f53a419a0beff57283da4ebfb9819}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"            # only for dry runs off the pod
READY_TIMEOUT="${READY_TIMEOUT:-900}"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$ENVDIR/sglang"

mkdir -p "$WORK"/{logs,results,tmp}
# One run at a time: a second copy would fight over the port and the checkout.
exec 9> "$WORK/.lock"
if command -v flock >/dev/null && ! flock -n 9; then
  echo "another run holds $WORK/.lock; this copy exits and leaves it alone"
  exit 0
fi
oom_kills() {
  { grep -h "^oom_kill " /sys/fs/cgroup/memory.events 2>/dev/null \
      || grep -h "^oom_kill " /sys/fs/cgroup/memory/memory.oom_control 2>/dev/null; } | awk '{print $2}' | head -1
}
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1; }
export HF_HOME="${HF_HOME:-$ENVDIR/hf}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
# shellcheck disable=SC1091
[ -f "$ENVDIR/env.sh" ] && source "$ENVDIR/env.sh"
if [ -z "${PYTHON_BIN:-}" ]; then
  [ -x "$ENVDIR/venv/bin/python" ] || { echo "FATAL: $ENVDIR/venv is missing; run the PR #56039 setup first."; exit 2; }
  # shellcheck disable=SC1091
  source "$ENVDIR/venv/bin/activate"
  PYTHON_BIN=python
fi

echo "=== [$(date -u +%H:%M:%S)] environment ==="
{
  date -u
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader 2>/dev/null
  nvidia-smi 2>/dev/null | grep -o "CUDA Version: [0-9.]*"
  (. /etc/os-release && echo "$PRETTY_NAME")
  $PYTHON_BIN -c "import sys, torch, transformers; print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__, '| cuda available', torch.cuda.is_available())"
} 2>&1 | tee "$WORK/results/environment.txt"

echo; echo "=== [$(date -u +%H:%M:%S)] commits ==="
if [ -z "${PR_SHA:-}" ]; then
  git -C "$REPO" fetch --quiet origin "$PR_BRANCH" || { echo "FATAL: could not fetch $PR_BRANCH"; exit 2; }
  PR_SHA="$(git -C "$REPO" rev-parse FETCH_HEAD)"
fi
git -C "$REPO" cat-file -e "$BASE_SHA^{commit}" 2>/dev/null || git -C "$REPO" fetch --quiet origin "$BASE_SHA" \
  || { echo "FATAL: base commit $BASE_SHA is not available"; exit 2; }
git -C "$REPO" merge-base --is-ancestor "$BASE_SHA" "$PR_SHA" || { echo "FATAL: $BASE_SHA is not an ancestor of $PR_SHA"; exit 2; }
{
  echo "PR_SHA=$PR_SHA"
  echo "BASE_SHA=$BASE_SHA"
  echo "commits in the PR: $(git -C "$REPO" rev-list --count "$BASE_SHA..$PR_SHA")"
  git -C "$REPO" diff --stat "$BASE_SHA" "$PR_SHA"
} | tee "$WORK/results/commits.txt"
git -C "$REPO" show "$PR_SHA:test/registered/unit/layers/test_offloader.py" > "$WORK/tmp/test_offloader_from_pr.py" \
  || echo "note: the PR has no test/registered/unit/layers/test_offloader.py"

if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  echo; echo "=== [$(date -u +%H:%M:%S)] model ==="
  $PYTHON_BIN - "$MODEL" <<'PY' || { echo "FATAL: model download failed"; exit 2; }
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))
PY
fi

if ! $PYTHON_BIN -c "import pytest" 2>/dev/null; then
  echo; echo "=== installing pytest into the virtualenv ==="
  uv pip install --quiet --python "$(command -v $PYTHON_BIN)" pytest || echo "note: pytest install failed; tests fall back to unittest"
fi

# Another job shares this machine's GPU: queue behind it instead of overlapping.
WAIT_FOR_PROC="${WAIT_FOR_PROC-verify_cuda_v2[.]sh}"
GO_FILE="${GO_FILE:-$WORK/GO}"
WAIT_MAX_MIN="${WAIT_MAX_MIN:-90}"
if [ -n "$WAIT_FOR_PROC" ]; then
  waited=0
  while pgrep -f "$WAIT_FOR_PROC" >/dev/null 2>&1; do
    if [ -e "$GO_FILE" ]; then echo "GO file present: not waiting any longer"; break; fi
    if [ "$waited" -ge $(( WAIT_MAX_MIN * 60 )) ]; then echo "waited $WAIT_MAX_MIN minutes: going ahead"; break; fi
    if [ $(( waited % 120 )) -eq 0 ]; then
      echo "[$(date -u +%H:%M:%S)] waiting for the other job on this machine ($WAIT_FOR_PROC) to finish; 'touch $GO_FILE' skips the wait"
    fi
    sleep 10; waited=$(( waited + 10 ))
  done
  echo "[$(date -u +%H:%M:%S)] no other job running: starting the server launches (waited ${waited}s)"
fi

COMMITS=("base:$BASE_SHA" "pr:$PR_SHA")
CONFIGS=(
  "noflag:"
  "group1:--offload-group-size 1"
  "issue:--offload-group-size 8 --offload-num-in-group 5 --offload-prefetch-step 1 --offload-mode cpu"
  "cpugb:--cpu-offload-gb 1"
)

SERVER_PID=""
stop_server() {
  # Only this script's own server: signal its process group, nothing else on the machine.
  [ -n "$SERVER_PID" ] || return 0
  kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 1 30); do pgrep -g "$SERVER_PID" >/dev/null 2>&1 || break; sleep 1; done
  kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null
  sleep 3
  SERVER_PID=""
}
trap stop_server EXIT

for commit in "${COMMITS[@]}"; do
  cname="${commit%%:*}"; sha="${commit#*:}"
  git -C "$REPO" checkout --quiet --detach "$sha" || { echo "checkout of $sha failed"; exit 1; }
  head_sha="$(git -C "$REPO" rev-parse HEAD)"
  has_fix="$(cd / && $PYTHON_BIN -c "import inspect, sglang.srt.layers.offloader as m; print('needs a model that declares' in inspect.getsource(m.OffloaderV2.wrap_modules))" 2>/dev/null | tail -1)"
  echo; echo "=== [$(date -u +%H:%M:%S)] commit $cname: HEAD=$head_sha, new check present in the imported module: $has_fix ==="

  for config in "${CONFIGS[@]}"; do
    name="${config%%:*}"; flags="${config#*:}"
    cell="${cname}_${name}"
    if [ -n "${ONLY_CELLS:-}" ] && [[ " $ONLY_CELLS " != *" $cell "* ]]; then continue; fi
    out="$WORK/results/$cell.json"
    log="$WORK/logs/server_$cell.log"
    if [ -f "$out" ]; then echo "[$cell] already done, skipping"; continue; fi

    cmd="$PYTHON_BIN -m sglang.launch_server --model-path $MODEL --host 127.0.0.1 --port $PORT $flags $EXTRA_FLAGS"
    echo; echo "--- [$(date -u +%H:%M:%S)] cell $cell"
    echo "launch: $cmd"
    oom_before="$(oom_kills)"; gpu_before="$(gpu_used)"
    start=$(date +%s)
    # shellcheck disable=SC2086
    (cd "$WORK" && exec setsid $cmd) 9>&- > "$log" 2>&1 &
    SERVER_PID=$!

    outcome="timeout"; exit_code=""
    while [ $(( $(date +%s) - start )) -lt "$READY_TIMEOUT" ]; do
      if grep -q "The server is fired up and ready to roll" "$log" 2>/dev/null; then outcome="ready"; break; fi
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        wait "$SERVER_PID"; exit_code=$?
        outcome="exited"; break
      fi
      sleep 2
    done
    elapsed=$(( $(date +%s) - start ))
    echo "[$cell] outcome=$outcome exit_code=${exit_code:-n/a} after ${elapsed}s"

    chat="$WORK/tmp/chat_$cell.json"; rm -f "$chat"
    if [ "$outcome" = ready ]; then
      $PYTHON_BIN "$SCRIPTS/chat.py" --base-url "http://127.0.0.1:$PORT" --model "$MODEL" --out "$chat"
    fi
    stop_server
    $PYTHON_BIN "$SCRIPTS/record.py" --cell "$cell" --commit "$head_sha" --has-fix "$has_fix" --flags "$flags" \
      --command "$cmd" --outcome "$outcome" --exit-code "${exit_code:-}" --elapsed "$elapsed" \
      --oom-before "$oom_before" --oom-after "$(oom_kills)" --gpu-used-before "$gpu_before" \
      --log "$log" --chat "$chat" --out "$out"
  done

  tests_out="$WORK/results/tests_$cname.txt"
  if [ "${SKIP_TESTS:-0}" != 1 ] && [ ! -f "$tests_out" ]; then
    echo; echo "--- [$(date -u +%H:%M:%S)] tests on commit $cname"
    {
      echo "commit: $head_sha"
      for target in "test/registered/model_loading/test_cpu_offloader.py" "$WORK/tmp/test_offloader_from_pr.py"; do
        [ -f "$REPO/$target" ] || [ -f "$target" ] || { echo "### $target: not present"; continue; }
        echo; echo "### \$ python -m pytest $target -q   (cwd: repository root)"
        (cd "$REPO" && $PYTHON_BIN -m pytest "$target" -q -p no:cacheprovider 2>&1 | tail -40)
        echo "exit code: ${PIPESTATUS[0]}"
      done
    } > "$tests_out.tmp" 2>&1
    mv "$tests_out.tmp" "$tests_out"
    tail -25 "$tests_out"
  fi
done

echo; echo "=== [$(date -u +%H:%M:%S)] matrix done ==="
$PYTHON_BIN "$SCRIPTS/summarize.py" --work "$WORK" --model "$MODEL"
echo "ALL DONE. Summary: $WORK/results/SUMMARY.md"
