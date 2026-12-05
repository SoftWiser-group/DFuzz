# DFuzz

DFuzz is a differential fuzzing framework that finds **silent errors in operator optimizations of LLM training frameworks**. Examples of such optimizations are fused or Triton kernels, `torch.compile`, and fused optimizers. A silent error raises no crash, NaN or warning, yet makes optimized training diverge from the reference.

DFuzz treats each optimization as a pair of training runs, one with the optimization enabled (ON) and one with it disabled (OFF). It then searches for the worst-case deviation between the two runs in two stages:

1. **Stage 1, configuration fuzzing.** A genetic algorithm searches the training configuration space for a configuration c\* that maximizes the multi-step loss discrepancy. The output is c\* and the step t\* at which the discrepancy peaks.
2. **Stage 2, input fuzzing.** From step t\* on, DFuzz optimizes the training batch of every step by projected gradient ascent in embedding space. The output is a complete input sequence X\*.

The worst case (c\*, X\*) is then compared with a **rounding-noise baseline**. Two replicas keep the reference implementation but perturb the replaced computation by unit-roundoff noise. An optimization is reported as a silent error when its noise ratio ρ = Δ\*/Δ_null exceeds 3.3. Instances with ρ ≥ 10 are trained for 3,000 steps to test whether the error degrades model quality.

## Repository layout

```
dfuzz/           the framework: paired training, Stage 1 and Stage 2 search, optimization adapters
experiments/     entry points for RQ1, RQ2 and RQ3, and the script that builds the result tables
scripts/         environment launchers, corpus preparation, teacher-model training
environments/    exact package versions of the three environments
tests/           CPU end-to-end test
instances.csv    the 126 optimization instances, with framework, model, corpus and environment
BUGS.md          the 7 bugs reported upstream (RQ4)
```

## Requirements

- **GPU.** An NVIDIA GPU with ≥ 48 GB of memory. The paper used RTX A6000 (Ampere) GPUs. Results are bitwise reproducible only on the same GPU architecture and library versions.
- **Three environments**, because the libraries under test pin incompatible versions. `instances.csv` gives each instance's environment.

  | Environment | Used for | Main packages ([full list](environments/)) |
  | --- | --- | --- |
  | `core` | Liger Kernel, PyTorch, Cut Cross-Entropy, bitsandbytes, Megatron FusedAdam | Python 3.12, torch 2.14.1+cu126, triton 3.8.0, transformers 5.17.0, liger-kernel 0.8.4, cut-cross-entropy 25.1.1, bitsandbytes 0.50.2, megatron-core 0.19.2 |
  | `unsloth` | Unsloth | as `core`, plus unsloth 2026.10.7 |
  | `ngc` | Megatron-LM fusions and Transformer Engine layers | Docker image `nvcr.io/nvidia/pytorch:25.04-py3`, plus megatron-core 0.19.2 and transformers 5.17.0 |

### Setup

```bash
# 1. Python environments (here with uv; any venv tool works). Data and caches go to ./work.
uv venv work/venvs/core --python 3.12
uv pip install --python work/venvs/core -r environments/core.txt \
    --extra-index-url https://download.pytorch.org/whl/cu126
uv venv work/venvs/unsloth --python 3.12
uv pip install --python work/venvs/unsloth -r environments/unsloth.txt \
    --extra-index-url https://download.pytorch.org/whl/cu126
# NGC container (Megatron-LM instances): install the extra packages once into work/pylib/ngc2504
scripts/ngc.sh pip install --target work/pylib/ngc2504 -r environments/ngc-overlay.txt

# 2. Corpus: shard 0 of FineWeb-Edu sample-10BT, tokenized twice
scripts/run_in_env.sh core python scripts/prepare_corpus.py --tokenizer TinyLlama/TinyLlama_v1.1 --tag llama32k
scripts/run_in_env.sh core python scripts/prepare_corpus.py --tokenizer Qwen/Qwen2.5-0.5B \
    --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --tag qwen2_152k   # only for liger.qwen2.*

# 3. Teacher model for the Liger distillation/divergence losses (~20 GPU-minutes)
CUDA_VISIBLE_DEVICES=0 scripts/run_in_env.sh core python scripts/train_teacher.py

# 4. Check the installation on CPU (about a minute)
scripts/run_in_env.sh core python -m pytest tests -q
```

## Running the experiments

Every command takes `--gpus` (default `0`). One worker process is started per listed GPU, and the GA evaluates its population in parallel on them. All runs use PyTorch's strict deterministic mode. Results go to `runs/<instance>/seed<seed>/`. Finished training runs are reused, so an interrupted command can simply be run again.

### RQ1: worst-case deviation and noise ratio of one instance

```bash
scripts/run_in_env.sh core python experiments/rq1_search.py --instance liger.llama.flce --gpus 0,1,2
scripts/run_in_env.sh core python experiments/rq1_noise.py --witness runs/liger.llama.flce/seed91001/witness.json
```

`witness.json` holds the configuration c\*, the 300-step input sequence X\* (chunk ids plus token edits), t\*, and Δ after Stage 1 and after Stage 2. `noise/result.json` holds Δ\*, Δ_null and ρ. For Megatron-LM instances (environment `ngc`), run the same commands inside the container. The container numbers its GPUs from 0:

```bash
GPU=1 scripts/run_in_env.sh ngc python experiments/rq1_search.py --instance megatron.bias_swiglu --gpus 0
```

All 126 instances of one environment:

```bash
for i in $(awk -F, '$5=="core" {print $1}' instances.csv); do
  scripts/run_in_env.sh core python experiments/rq1_search.py --instance "$i" --gpus 0,1,2
  scripts/run_in_env.sh core python experiments/rq1_noise.py --witness "runs/$i/seed91001/witness.json"
done
```

Compute cost in the paper's runs, per instance on one A6000: Stage 1 took a median of 0.5 GPU-hours (40 configurations × 300 steps), Stage 2 about 6 minutes, and the noise replay about 2 minutes.

### RQ2: random baselines (same budget)

```bash
# random configurations instead of the GA (then the usual Stage 2)
python experiments/rq1_search.py --instance liger.llama.flce --config-method random
# random directions instead of the input gradient in Stage 2 (the paper takes the median over seeds 0, 1, 2)
python experiments/rq1_search.py --instance liger.llama.flce --input-method random --input-seed 0
```

Stage 1 results are reused when only the Stage 2 method changes. The extra witnesses are written as `witness_random<k>.json`.

### RQ3: training impact

For instances with ρ ≥ 10:

```bash
scripts/run_in_env.sh core python experiments/rq3_long.py --witness runs/liger.nemotron.flce/seed91001/witness.json --gpus 0,1,2
```

This trains OFF, ON and the two noise replicas for 3,000 steps from initializations 91001, 91002 and 91003. Each initialization took about 0.5 GPU-hours in the paper.

- **Inputs.** X\* is used for the first 300 steps, then the natural continuation of the input stream.
- **Quality metric.** Held-out probe NLL. Standalone losses (`liger.loss.*`) use the held-out validation loss instead.
- **Degradation.** An initialization counts as degraded when ON ends worse than OFF by more than either noise replica differs from OFF.
- **Learning-rate retry.** If OFF or a noise replica diverges, the group is re-run with the learning rate scaled by 0.3, then by 0.1. A retry never happens because ON alone diverges.

### Tables

```bash
python experiments/report.py --runs runs --out results
```

This writes the following files to `results/`:

- `rq1_deviations.csv`: per instance, the precision of c\*, t\*, Δ after each stage, Δ_null, ρ and the verdict.
- `rq1_thresholds.csv`: how many instances exceed ρ > 2, 3.3, 5 and 10.
- `rq3_training.csv`: per instance and initialization, the final quality and whether it degraded.
