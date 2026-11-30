#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Sync locally modified llama.cpp-inkling2-amd source tree and Phase 4 scripts to Dual-AMD-Lab.
# Does not invoke git push or touch remote git remotes; uses rsync over SSH directly.
# Usage: bash p4_sync_to_lab.sh [ssh_host]
set -euo pipefail

REMOTE_HOST="${1:-${LAB_REMOTE_HOST:-lab-host}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
LOCAL_SRC="$DEPLOY_ROOT/src/llama.cpp-inkling2-amd"
REMOTE_SRC="${REMOTE_SRC:-${REPO_ROOT}/src/llama.cpp-inkling2-amd}"

echo "=== Syncing source tree to ${REMOTE_HOST}:${REMOTE_SRC} ==="
rsync -avz --delete \
  --exclude='.git/' \
  --exclude='build*/' \
  --exclude='phase3/' \
  --exclude='phase4/' \
  "$LOCAL_SRC/" "${REMOTE_HOST}:${REMOTE_SRC}/"

echo "=== Syncing Phase 4 benchmark and production scripts ==="
ssh "$REMOTE_HOST" "mkdir -p '${REMOTE_SRC}/phase4/scripts' '${REMOTE_SRC}/phase4/production'"
rsync -avz "$DEPLOY_ROOT/scripts/benchmarks/phase4/" "${REMOTE_HOST}:${REMOTE_SRC}/phase4/scripts/"
rsync -avz "$DEPLOY_ROOT/scripts/production/" "${REMOTE_HOST}:${REMOTE_SRC}/phase4/production/"

echo "=== Sync complete ==="
echo "Next on ${REMOTE_HOST}:"
echo "  bash ${REMOTE_SRC}/phase4/scripts/p4_step1_build_and_verify.sh"
echo "  bash ${REMOTE_SRC}/phase4/scripts/p4_step2_bench_phase_b_c.sh"
