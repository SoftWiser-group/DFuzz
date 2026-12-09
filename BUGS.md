# Bugs reported upstream (RQ4)

Seven bugs found during the study. Each one was reproduced on the library's latest `main` branch before it was reported. Status as of 2026-12-09.

| # | Issue | Project | Category | Summary | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [linkedin/Liger-Kernel#1697](https://github.com/linkedin/Liger-Kernel/issues/1697) | Liger Kernel | C2: low-precision handling | Under `fp16-amp`, the fused loss kernels (`fused_linear_jsd`, `fused_linear_kl_div`, distillation and preference losses) compute gradients in fp16 inside the forward pass before `GradScaler` scales the loss, so most of them underflow to zero | Fix submitted for JSD in [PR #1772](https://github.com/linkedin/Liger-Kernel/pull/1772); chunked losses in progress |
| 2 | [pytorch/pytorch#206895](https://github.com/pytorch/pytorch/issues/206895) | PyTorch | C2: low-precision handling | Under fp32 with TF32 enabled, `FlexAttention` truncates fp32 operands to TF32 instead of rounding them to nearest even | Triaged |
| 3 | [NVIDIA/Megatron-LM#2770](https://github.com/NVIDIA/Megatron-LM/issues/2770) | Megatron-LM | C4: optimization wiring | `--use-te-activation-func` is parsed but not passed to non-MoE GPT layer specs | Fixed |
| 4 | [linkedin/Liger-Kernel#1698](https://github.com/linkedin/Liger-Kernel/issues/1698) | Liger Kernel | C4: optimization wiring | Applying Liger to an existing OLMo 2 model (the Trainer path) leaves `q_norm`/`k_norm` unpatched | Patch proposed |
| 5 | [linkedin/Liger-Kernel#1699](https://github.com/linkedin/Liger-Kernel/issues/1699) | Liger Kernel | C4: optimization wiring | `cross_entropy=True` on Nemotron patches a symbol that the model's loss path never calls, so Liger's kernel never runs | Fix submitted in [PR #1741](https://github.com/linkedin/Liger-Kernel/pull/1741) |
| 6 | [NVIDIA/Megatron-LM#2459](https://github.com/NVIDIA/Megatron-LM/issues/2459) | Megatron-LM | By-product of building the test harness | CUDA device-side assert with `TP=1` and a custom vocabulary size | Fixed |
| 7 | [NVIDIA/Megatron-LM#2458](https://github.com/NVIDIA/Megatron-LM/issues/2458) | Megatron-LM | By-product of building the test harness | Deadlock in world-size initialization when only some of the GPUs are used | Fixed |
