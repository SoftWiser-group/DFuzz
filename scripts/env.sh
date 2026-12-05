# Source before running anything:  source scripts/env.sh [core|unsloth]
# Data, models and caches live under $DFUZZ_WORK (default: ./work); virtual environments under $DFUZZ_WORK/venvs.
export DFUZZ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DFUZZ_WORK="${DFUZZ_WORK:-$DFUZZ_ROOT/work}"
export HF_HOME="${HF_HOME:-$DFUZZ_WORK/cache/hf}"
export TRITON_CACHE_DIR="$DFUZZ_WORK/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$DFUZZ_WORK/cache/inductor"
export TMPDIR="$DFUZZ_WORK/cache/tmp"
# Unsloth writes generated modules relative to the working directory unless told otherwise.
export UNSLOTH_COMPILE_LOCATION="$DFUZZ_WORK/cache/unsloth_compiled_cache"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
# Few CPU threads per process (GPU jobs need few).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export DFUZZ_THREADS="${DFUZZ_THREADS:-2}"
# Deterministic cuBLAS GEMMs need a fixed workspace.
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
mkdir -p "$TMPDIR"
if [ -n "${1:-}" ]; then
  # shellcheck disable=SC1090
  source "$DFUZZ_WORK/venvs/$1/bin/activate"
fi
