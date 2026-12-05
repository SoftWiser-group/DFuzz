#!/usr/bin/env bash
# Run a command in one of DFuzz's environments.
#   scripts/run_in_env.sh core    python experiments/rq1_search.py --instance liger.llama.rms_norm
#   scripts/run_in_env.sh unsloth python ...
#   GPU=1,2,3 scripts/run_in_env.sh ngc python ...   (container sees GPUs as 0..n-1)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME="$1"; shift
case "$ENV_NAME" in
  core|unsloth)
    # shellcheck disable=SC1091
    source "$ROOT/scripts/env.sh" "$ENV_NAME"
    exec "$@" ;;
  ngc)
    exec "$ROOT/scripts/ngc.sh" "$@" ;;
  *) echo "unknown environment $ENV_NAME" >&2; exit 2 ;;
esac
