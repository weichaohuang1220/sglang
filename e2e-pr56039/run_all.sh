#!/usr/bin/env bash
# Entry point: setup, then the matrix. Run under nohup or tmux:
#   nohup bash run_all.sh > /root/pr56039/run_all.out 2>&1 &
set -uo pipefail
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK="${WORK:-/root/pr56039}"
mkdir -p "$WORK"
date -u
bash "$SCRIPTS/setup.sh" || { echo "SETUP FAILED"; exit 1; }
bash "$SCRIPTS/run_matrix.sh" || { echo "MATRIX FAILED"; exit 1; }
date -u
echo "ALL DONE. Summary: $WORK/results/SUMMARY.md"
