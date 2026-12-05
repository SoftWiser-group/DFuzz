#!/usr/bin/env bash
# Run a command inside the NGC PyTorch 25.04 container (Megatron-Core subjects).
#   GPU=1 scripts/ngc.sh python experiments/rq1_search.py --instance megatron.bias_gelu
# Additional packages (environments/ngc-overlay.txt) are installed once into work/pylib/ngc2504:
#   scripts/ngc.sh pip install --target work/pylib/ngc2504 -r environments/ngc-overlay.txt
# Everything the container writes goes to the mounted repository.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU="${GPU:-0}"
NAME="${NAME:-dfuzz-ngc-$$}"
exec docker run --rm --name "$NAME" --gpus "\"device=${GPU}\"" --ipc=host --network host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -u "$(id -u):$(id -g)" \
  -e HOME=/workspace/dfuzz/work/cache/home \
  -e DFUZZ_WORK=/workspace/dfuzz/work \
  -e PYTHONPATH=/workspace/dfuzz/work/pylib/ngc2504:/workspace/dfuzz \
  -e HF_HOME=/workspace/dfuzz/work/cache/hf \
  -e TRITON_CACHE_DIR=/workspace/dfuzz/work/cache/triton_ngc \
  -e TORCHINDUCTOR_CACHE_DIR=/workspace/dfuzz/work/cache/inductor_ngc \
  -e TMPDIR=/workspace/dfuzz/work/cache/tmp \
  -e PYTHONPYCACHEPREFIX=/workspace/dfuzz/work/cache/pycache_ngc \
  -e CUBLAS_WORKSPACE_CONFIG=":4096:8" \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e DFUZZ_THREADS=2 \
  -e OPENBLAS_NUM_THREADS=2 -e NUMEXPR_NUM_THREADS=2 -e RAYON_NUM_THREADS=1 \
  -e TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}" \
  -e MAX_JOBS="${MAX_JOBS:-1}" \
  -e TOKENIZERS_PARALLELISM=false -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
  -w /workspace/dfuzz -v "$ROOT":/workspace/dfuzz \
  nvcr.io/nvidia/pytorch:25.04-py3 "$@"
