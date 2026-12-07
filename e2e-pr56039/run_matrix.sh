#!/usr/bin/env bash
# Launch the server once per (commit, logging flags) cell and send the requests.
# Safe to re-run: cells that already have a result file are skipped.
set -uo pipefail

WORK="${WORK:-/root/pr56039}"
MODEL="${MODEL:-Qwen/Qwen3-VL-2B-Instruct}"
PORT="${PORT:-30000}"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="$WORK/hf"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
# shellcheck disable=SC1091
[ -f "$WORK/env.sh" ] && source "$WORK/env.sh"
# shellcheck disable=SC1091
source "$WORK/venv/bin/activate"
# shellcheck disable=SC1091
source "$WORK/commits.env"

COMMITS=("base:$BASE_SHA" "pr:$PR_SHA")
LOGCFGS=(
  "off:"
  "level1:--log-requests --log-requests-level 1"
  "level2:--log-requests"
  "level3:--log-requests --log-requests-level 3"
)
[ -n "${ONLY_CELLS:-}" ] && echo "ONLY_CELLS=$ONLY_CELLS"

stop_server() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
  fi
  pkill -9 -f "sglang.launch_server" 2>/dev/null || true
  pkill -9 -f "sglang::" 2>/dev/null || true
  sleep 3
  SERVER_PID=""
}
trap stop_server EXIT

for commit in "${COMMITS[@]}"; do
  cname="${commit%%:*}"; sha="${commit#*:}"
  for logcfg in "${LOGCFGS[@]}"; do
    lname="${logcfg%%:*}"; flags="${logcfg#*:}"
    cell="${cname}_${lname}"
    if [ -n "${ONLY_CELLS:-}" ] && [[ " $ONLY_CELLS " != *" $cell "* ]]; then continue; fi
    out="$WORK/results/$cell.json"
    log="$WORK/logs/server_$cell.log"
    if [ -f "$out" ]; then echo "[$cell] already done, skipping"; continue; fi

    echo; echo "=== [$(date -u +%H:%M:%S)] cell $cell: commit $sha, flags: ${flags:-(none)} ==="
    git -C "$WORK/sglang" checkout --quiet --detach "$sha" || { echo "checkout failed"; exit 1; }
    head_sha="$(git -C "$WORK/sglang" rev-parse HEAD)"
    has_fix="$(cd / && python -c "import sglang.srt.observability.request_logger as m; print(hasattr(m.RequestLogger, '_with_decoded_text_for_logging'))" 2>/dev/null | tail -1)"
    echo "HEAD=$head_sha request_logger_has_fix=$has_fix"

    cmd="python -m sglang.launch_server --model-path $MODEL --host 127.0.0.1 --port $PORT $flags"
    echo "launch: $cmd"
    # shellcheck disable=SC2086
    (cd "$WORK" && exec setsid $cmd) > "$log" 2>&1 &
    SERVER_PID=$!

    ready=0
    for _ in $(seq 1 240); do   # up to 20 minutes
      if grep -q "The server is fired up and ready to roll" "$log" 2>/dev/null; then ready=1; break; fi
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
      sleep 5
    done
    if [ "$ready" != 1 ]; then
      echo "[$cell] SERVER DID NOT BECOME READY; last log lines:"; tail -40 "$log"
      stop_server
      exit 1
    fi
    echo "[$cell] server ready"

    python "$SCRIPTS/client.py" --base-url "http://127.0.0.1:$PORT" --model "$MODEL" \
      --out "$out.tmp" --label "$cell"
    rc=$?
    python - "$out.tmp" "$out" "$head_sha" "$has_fix" "$cmd" <<'PY'
import json, sys
src, dst, sha, has_fix, cmd = sys.argv[1:6]
try:
    record = json.load(open(src))
except Exception as error:
    record = {"client_error": repr(error), "requests": []}
record.update(commit=sha, request_logger_has_fix=has_fix, launch_command=cmd)
json.dump(record, open(dst, "w"), indent=2, ensure_ascii=False)
PY
    rm -f "$out.tmp"
    [ "$rc" != 0 ] && echo "[$cell] client exited with $rc"
    stop_server
  done
done

echo; echo "=== matrix done ==="
python "$SCRIPTS/summarize.py" --work "$WORK"
