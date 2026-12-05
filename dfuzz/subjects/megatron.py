"""Megatron-Core subjects: kernel fusions toggled through ``TransformerConfig``.

Replicas run Megatron's own training stack (GPTModel with the local layer
spec, ``Float16Module`` for bf16/fp16, ``DistributedDataParallel`` with fp32
``main_grad`` buffers, and the Megatron optimizer with fp32 master weights), so
fusions that only exist inside this stack - such as
``gradient_accumulation_fusion``, which writes weight gradients straight into
``main_grad`` - are exercised as in real Megatron training.

ON and OFF differ only in the fusion flag of the replica's
``TransformerConfig``; both start from the same base weights.  Megatron falls
back to the unfused path silently when a fused kernel does not support the
current shapes, so an ON trajectory that equals OFF bit for bit is reported as
"inactive" rather than "safe".

Runs inside the NGC PyTorch container (``scripts/ngc.sh``), which provides Apex
and Transformer Engine.  Precision mapping: ``bf16-*`` -> Megatron bf16 (bf16
parameters, fp32 master weights), ``fp16-amp`` -> Megatron fp16 with dynamic loss
scaling, ``fp32`` -> fp32.
"""

from __future__ import annotations

import math
import socket
from importlib.metadata import version
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from ..core.config import TrainConfig
from ..core.perturb import NoiseSource, perturb_param_grads, perturbed
from ..core.replica import lr_lambda
from ..core.switchboard import SWITCHBOARD, Behaviour, activate
from .base import Role, Subject

_INITIALISED = False


def init_megatron() -> None:
    global _INITIALISED
    if _INITIALISED:
        return
    import torch.distributed as dist
    from megatron.core import parallel_state

    import os

    # Transformer Engine picks non-deterministic attention backward kernels unless told otherwise.
    os.environ.setdefault("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    if not dist.is_initialized():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(1, 1)
    _INITIALISED = True


def seed_megatron(seed: int) -> None:
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed

    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)


def sync_rng_tracker() -> None:
    """Re-derive Megatron's CUDA RNG tracker from the seed the runner set for this forward pass.

    Megatron draws attention dropout from tracker states of its own
    (``get_cuda_rng_tracker().fork()``), which ``torch.manual_seed`` does not
    reset and which advance with every forward pass.  Replicas run one after
    the other in lockstep, so without this each replica (OFF, ON, the nulls)
    got different attention-dropout masks at every step.  The default CUDA
    generator is left as the runner set it.
    """
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed

    state = torch.cuda.get_rng_state()
    model_parallel_cuda_manual_seed(torch.initial_seed() % 2**31)
    torch.cuda.set_rng_state(state)


def _dtype(cfg: TrainConfig) -> torch.dtype:
    if cfg.precision.startswith("bf16"):
        return torch.bfloat16
    if cfg.precision == "fp16-amp":
        return torch.float16
    return torch.float32


def transformer_config(cfg: TrainConfig, flags: dict[str, Any]):
    from megatron.core.transformer import TransformerConfig
    from megatron.core.transformer.enums import AttnBackend

    gpt2 = cfg.family == "gpt2"
    dt = _dtype(cfg)
    kw: dict[str, Any] = dict(
        num_layers=cfg.num_layers,
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_heads,
        num_query_groups=cfg.kv_heads,
        ffn_hidden_size=cfg.ffn_size,
        kv_channels=cfg.dim_per_head,
        hidden_dropout=cfg.dropout,
        attention_dropout=cfg.dropout,
        normalization="LayerNorm" if gpt2 else "RMSNorm",
        layernorm_epsilon=cfg.norm_eps,
        add_bias_linear=gpt2,
        gated_linear_unit=not gpt2,
        activation_func=F.gelu if gpt2 else F.silu,
        init_method_std=cfg.init_std,
        use_cpu_initialization=True,
        bf16=dt == torch.bfloat16,
        fp16=dt == torch.float16,
        params_dtype=dt,
        pipeline_dtype=dt,
        attention_backend=AttnBackend.local,
        bias_activation_fusion=False,
        masked_softmax_fusion=False,
        bias_dropout_fusion=False,
        apply_rope_fusion=False,
        persist_layer_norm=False,
        gradient_accumulation_fusion=False,
        cross_entropy_loss_fusion=False,
    )
    kw.update(flags)
    return TransformerConfig(**kw)


def build_gpt(cfg: TrainConfig, vocab_size: int, flags: dict[str, Any]) -> torch.nn.Module:
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import (get_gpt_layer_local_spec,
                                                          get_gpt_layer_with_transformer_engine_spec)

    from megatron.core.transformer.enums import AttnBackend

    flags = dict(flags)
    layer_spec = flags.pop("_spec", "local")  # "te": Transformer Engine layers instead of Megatron's local ones
    if "_attn" in flags:  # string form, so that subject definitions need not import Megatron
        flags["attention_backend"] = getattr(AttnBackend, flags.pop("_attn"))
    tcfg = transformer_config(cfg, flags)
    # Megatron-Core's LocalSpecProvider.layer_norm(rms_norm=True) rebinds the
    # module-global ``LNImpl`` to WrappedTorchNorm, so every LayerNorm model built
    # later in the same process silently loses Apex FusedLayerNorm.
    # Restore the fresh-process default so each replica gets what a user gets.
    from megatron.core.models import backends

    if tcfg.normalization == "LayerNorm" and getattr(backends, "HAVE_APEX", False):
        backends.LNImpl = backends.FusedLayerNorm
    if layer_spec == "te":
        spec = get_gpt_layer_with_transformer_engine_spec()
    else:
        spec = get_gpt_layer_local_spec(normalization=tcfg.normalization)
    # GPTModel records its attention backend in process-wide NVTE_*_ATTN variables and refuses a
    # model whose backend differs from an earlier one; persistent workers build many models.
    import os

    for k in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        os.environ.pop(k, None)
    return GPTModel(
        config=tcfg,
        transformer_layer_spec=spec,
        vocab_size=vocab_size,
        max_sequence_length=max(cfg.seq_len, 2048),
        position_embedding_type="learned_absolute" if cfg.family == "gpt2" else "rope",
        share_embeddings_and_output_weights=cfg.tie_embeddings,
        rotary_base=int(cfg.rope_theta),
    )


class MegatronReplica:
    """Same interface as :class:`dfuzz.core.replica.Replica`, on Megatron's stack."""

    def __init__(self, name: str, cfg: TrainConfig, gpt: torch.nn.Module, behaviour: Behaviour,
                 device: torch.device, trainable: bool, deterministic: bool = True) -> None:
        from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
        from megatron.core.transformer.module import Float16Module

        self.name = name
        self.cfg = cfg
        self.behaviour = behaviour
        self.device = device
        self.deterministic = deterministic
        self.scaler = None  # loss scaling is internal to the Megatron optimizer
        tcfg = gpt.config
        gpt = gpt.to(device)
        module = Float16Module(tcfg, gpt) if (tcfg.bf16 or tcfg.fp16) else gpt
        ddp_cfg = DistributedDataParallelConfig(grad_reduce_in_fp32=True, overlap_grad_reduce=False,
                                                use_distributed_optimizer=False)
        self.model = DistributedDataParallel(config=tcfg, ddp_config=ddp_cfg, module=module)
        # Parameters in one canonical order, sorted by their local-spec names: distances pair parameters by
        # position, and the Transformer Engine spec registers them in another order (its norms live inside the
        # following linear).
        named = sorted(((n, p) for n, p in self.model.named_parameters() if p.requires_grad),
                       key=lambda item: _local_name(item[0]))
        self.params = [p for _, p in named]
        self.param_names = [n for n, _ in named]
        self.optimizer = None
        self.step_count = 0
        self._lr = lr_lambda(cfg)
        if trainable:
            from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

            ocfg = OptimizerConfig(
                optimizer="adam", lr=cfg.lr, min_lr=0.0, weight_decay=cfg.weight_decay,
                adam_beta1=cfg.beta1, adam_beta2=cfg.beta2, adam_eps=cfg.adam_eps,
                bf16=tcfg.bf16, fp16=tcfg.fp16, params_dtype=tcfg.params_dtype,
                clip_grad=cfg.grad_clip, use_distributed_optimizer=False,
                initial_loss_scale=2.0**16 if tcfg.fp16 else None,
            )
            self.optimizer = get_megatron_optimizer(ocfg, [self.model])
        self.model.zero_grad_buffer()

    # ----------------------------------------------------------------------
    def _io(self, x: torch.Tensor):
        inp = x[:, :-1].contiguous()
        lab = x[:, 1:].contiguous()
        pos = torch.arange(inp.shape[1], device=x.device).unsqueeze(0).expand_as(inp)
        return inp, lab, pos

    def forward_backward(self, x: torch.Tensor, backward: bool = True, loss_scale: float = 1.0) -> torch.Tensor:
        inp, lab, pos = self._io(x)
        sync_rng_tracker()  # every caller seeds torch.manual_seed first; same masks for every replica
        if not self.deterministic:  # the "nondet" role: PyTorch's default kernels for this replica only
            torch.use_deterministic_algorithms(False)
        try:
            with activate(self.behaviour):
                loss = self.model(inp, pos, None, labels=lab).float().mean()
                if backward:
                    if self.optimizer is not None:
                        self.optimizer.scale_loss(loss).backward()
                    else:
                        (loss * loss_scale).backward()
        finally:
            if not self.deterministic:
                torch.use_deterministic_algorithms(True, warn_only=False)
        return loss.detach()

    def _grad_scale(self) -> float:
        return float(self.optimizer.get_loss_scale()) if self.optimizer is not None else 1.0

    def unscale_(self) -> None:
        self.model.finish_grad_sync()

    def grads(self) -> list[torch.Tensor]:
        s = self._grad_scale()
        return [p.main_grad / s if s != 1.0 else p.main_grad for p in self.params]

    def step(self) -> dict:
        lr = self.cfg.lr * self._lr(self.step_count)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        ok, gnorm, _ = self.optimizer.step()
        self.model.zero_grad_buffer()
        self.optimizer.zero_grad()
        self.step_count += 1
        self._last_lr = lr
        return {"grad_norm": float(gnorm) if gnorm is not None else math.nan, "lr": lr, "skipped": not ok}

    def zero_grad(self) -> None:
        self.model.zero_grad_buffer()
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def load_params_from(self, other: "MegatronReplica") -> None:
        if self.param_names == other.param_names:
            pairs = list(zip(self.params, other.params))
        else:  # local spec vs Transformer Engine spec: norms live inside the following linear in TE
            mine = dict(zip(self.param_names, self.params))
            pairs = []
            for name, src in zip(other.param_names, other.params):
                dst = next((mine[k] for k in (name, _te_name(name), _local_name(name)) if k in mine), None)
                if dst is None:
                    raise RuntimeError(f"replicas have different parameter layouts ({name})")
                pairs.append((dst, src))
            if len(pairs) != len(self.params):
                raise RuntimeError("replicas have different parameter layouts")
        for dst, src in pairs:
            dst.copy_(src)
        if self.optimizer is not None:
            self.optimizer.reload_model_params()

    @torch.no_grad()
    def logprobs(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        try:
            pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0).expand_as(x)
            with activate(self.behaviour):
                logits = self.model(x, pos, None)
            return torch.log_softmax(logits.float(), dim=-1)
        finally:
            self.model.train()


# --------------------------------------------------------------- null sites --

def _null_activation(model: torch.nn.Module, noise: NoiseSource) -> None:
    from megatron.core.transformer.mlp import MLP

    model.config.activation_func = perturbed(model.config.activation_func, noise)
    for m in model.modules():
        if isinstance(m, MLP):
            m.activation_func = perturbed(m.activation_func, noise)


def _null_softmax(model: torch.nn.Module, noise: NoiseSource) -> None:
    from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax

    for m in model.modules():
        if isinstance(m, FusedScaleMaskSoftmax):
            m.forward_torch_softmax = perturbed(m.forward_torch_softmax, noise)


def _null_bda(model: torch.nn.Module, noise: NoiseSource) -> None:
    from megatron.core.transformer.transformer_layer import TransformerLayer

    for m in model.modules():
        if isinstance(m, TransformerLayer):
            for attr in ("self_attn_bda", "mlp_bda"):
                orig = getattr(m, attr)
                setattr(m, attr, lambda training, fused, _o=orig: perturbed(_o(training, fused), noise))


def _null_weight_grads(model: torch.nn.Module, noise: NoiseSource) -> None:
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear

    weights, seen = [], set()
    for m in model.modules():
        if not isinstance(m, (ColumnParallelLinear, RowParallelLinear)):
            continue
        weight = m.weight
        # A tied output layer receives the embedding weight in its forward call
        # and deliberately allocates no independent weight parameter.
        if weight is None and m is getattr(model, "output_layer", None):
            weight = model.shared_embedding_or_output_weight()
        if weight is None:
            raise ValueError("cannot locate the weight for a Megatron gradient noise control")
        if id(weight) not in seen:
            weights.append(weight)
            seen.add(id(weight))
    model._dfuzz_hooks = perturb_param_grads(weights, noise)


def _null_layernorm(model: torch.nn.Module, noise: NoiseSource) -> None:
    for m in model.modules():
        if "LayerNorm" in type(m).__name__ or "Norm" in type(m).__name__:
            if any(True for _ in m.parameters(recurse=False)):
                m.forward = perturbed(m.forward, noise)
                perturb_param_grads(list(m.parameters(recurse=False)), noise)


def _null_layers(model: torch.nn.Module, noise: NoiseSource) -> None:
    """Whole-layer null (for the Transformer Engine spec, which replaces norms, GEMMs and attention):
    perturb the attention and MLP blocks, the norms, and the gradients of every linear weight."""
    from megatron.core.transformer.transformer_layer import TransformerLayer

    for m in model.modules():
        if isinstance(m, TransformerLayer):
            for sub in (m.self_attention, m.mlp, m.input_layernorm, m.pre_mlp_layernorm):
                if any(True for _ in sub.parameters()):
                    sub.forward = perturbed(sub.forward, noise)
    weights = [p for n, p in model.named_parameters() if n.endswith("weight") and p.ndim == 2]
    model._dfuzz_hooks = perturb_param_grads(weights, noise)


_TE_KEYS = (("input_layernorm.", "self_attention.linear_qkv.layer_norm_"),
            ("pre_mlp_layernorm.", "mlp.linear_fc1.layer_norm_"))


def _te_name(name: str) -> str:
    for a, b in _TE_KEYS:
        if f".{a}" in name:
            return name.replace(a, b)
    return name


def _local_name(name: str) -> str:
    for a, b in _TE_KEYS:
        if b in name:
            return name.replace(b, a)
    return name


def _to_te_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Local-spec parameter names -> TE-spec names (norms fused into the following linear)."""
    out = {}
    for k, v in state.items():
        for a, b in _TE_KEYS:
            if f".{a}" in k:
                k = k.replace(a, b)
                break
        out[k] = v
    return out


def _site(owner_path: str, attr: str) -> Callable[[], tuple[Any, str]]:
    def get() -> tuple[Any, str]:
        import importlib

        return importlib.import_module(owner_path), attr

    return get


class MegatronSubject(Subject):
    framework = "megatron-core"
    supports_forward_controls = False
    supports_reference = False
    extra_tokens = 1  # input = seq_len tokens exactly (fused kernels check seq % 4 etc.)

    def __init__(self, name: str, family: str, flags: dict[str, Any], null_kind: str, description: str,
                 extra_off: Optional[dict[str, Any]] = None) -> None:
        super().__init__()
        self.name = name
        self.family = family
        self.flags = flags
        self.extra_off = extra_off or {}
        self.null_kind = null_kind
        self.description = description
        # The fused bias-dropout-add is torch.compile'd (Megatron's jit_fuser); inductor draws its
        # own dropout masks.
        self.same_dropout_masks = not flags.get("bias_dropout_fusion", False)

    def build_base(self, cfg: TrainConfig, vocab_size: int) -> torch.nn.Module:
        init_megatron()
        seed_megatron(cfg.seed)
        return build_gpt(cfg, vocab_size, dict(self.extra_off))

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        site = {"rope": _site("megatron.core.transformer.attention", "apply_rotary_pos_emb"),
                "ce": _site("megatron.core.tensor_parallel", "vocab_parallel_cross_entropy")}.get(self.null_kind)
        if site is not None:
            owner, attr = site()
            existing = SWITCHBOARD.site_for(owner, attr)
            fn = existing.off_impl if existing else getattr(owner, attr)
            s = existing or SWITCHBOARD.install(owner, attr, fn, fn, f"megatron:{attr}")
            self.register_sites({s.site_id: fn})  # ON = OFF function; the flag lives in the config

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        if role.kind != "null":
            return
        installer = {"activation": _null_activation, "softmax": _null_softmax, "bda": _null_bda,
                     "wgrad": _null_weight_grads, "layernorm": _null_layernorm,
                     "layers": _null_layers}.get(self.null_kind)
        if installer is not None:
            installer(model, noise)

    def make_replica(self, exp: Any, role: Role, noise: Optional[NoiseSource], trainable: bool) -> Any:
        if role.kind == "ref":
            raise ValueError("Megatron subjects have no float64 reference")
        flags = dict(self.extra_off)
        if role.kind == "on":
            flags.update(self.flags)
        seed_megatron(exp.cfg.seed)
        gpt = build_gpt(exp.cfg, exp.vocab_size, flags)
        state = exp.base.state_dict()
        if flags.get("_spec") == "te":
            missing, unexpected = gpt.load_state_dict(_to_te_state(state), strict=False)
            if unexpected or any(not k.endswith("_extra_state") for k in missing):
                raise RuntimeError(f"TE spec weight mapping failed: missing={missing} unexpected={unexpected}")
        else:
            gpt.load_state_dict(state, strict=True)
        self.prepare(gpt, role, noise)
        if role.kind == "flip":
            from .base import compute_dtype, flip_one_bit

            flip_one_bit([p for p in gpt.parameters() if p.requires_grad], role.seed, compute_dtype(exp.cfg))
        return MegatronReplica(role.name, exp.cfg, gpt, self.behaviour(role, noise), exp.device, trainable,
                               deterministic=role.kind != "nondet")

    def describe(self) -> dict[str, Any]:
        d = {**super().describe(), "flags": {k: str(v) for k, v in self.flags.items()},
             "description": self.description, "version": version("megatron-core")}
        try:
            import transformer_engine

            d["transformer_engine"] = transformer_engine.__version__
        except ImportError:
            pass
        return d


def _m(name: str, family: str, flags: dict, null_kind: str, desc: str, extra_off: Optional[dict] = None):
    return lambda: MegatronSubject(name, family, flags, null_kind, desc, extra_off)


SUBJECTS = {
    "megatron.bias_gelu": _m("megatron.bias_gelu", "gpt2", {"bias_activation_fusion": True}, "activation",
                             "fused bias + GeLU (tanh approximation)"),
    "megatron.bias_swiglu": _m("megatron.bias_swiglu", "llama", {"bias_activation_fusion": True}, "activation",
                               "fused bias + SwiGLU"),
    "megatron.bias_dropout": _m("megatron.bias_dropout", "gpt2", {"bias_dropout_fusion": True}, "bda",
                                "fused bias + dropout + residual add"),
    "megatron.masked_softmax": _m("megatron.masked_softmax", "gpt2", {"masked_softmax_fusion": True}, "softmax",
                                  "fused scale + mask + softmax (Apex CUDA kernel)"),
    "megatron.rope": _m("megatron.rope", "llama", {"apply_rope_fusion": True}, "rope", "fused RoPE (TE)"),
    "megatron.cross_entropy": _m("megatron.cross_entropy", "gpt2", {"cross_entropy_loss_fusion": True}, "ce",
                                 "fused vocab-parallel cross-entropy (native)"),
    "megatron.cross_entropy_te": _m("megatron.cross_entropy_te", "gpt2",
                                    {"cross_entropy_loss_fusion": True, "cross_entropy_fusion_impl": "te"}, "ce",
                                    "fused cross-entropy (Transformer Engine)"),
    "megatron.grad_acc": _m("megatron.grad_acc", "gpt2", {"gradient_accumulation_fusion": True}, "wgrad",
                            "weight-gradient GEMM fused with main_grad accumulation (Apex)"),
    "megatron.persist_ln": _m("megatron.persist_ln", "gpt2", {"persist_layer_norm": True}, "layernorm",
                              "persistent LayerNorm kernel (Apex FastLayerNorm)"),
    # TE's flash / fused (cuDNN) attention has no deterministic backward on Ampere with TE 2.2
    # (NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 disables every backend), so these use TE's unfused attention.
    # OFF gets the same attention_backend setting (it does not change Megatron's local attention).
    "megatron.te_spec": _m("megatron.te_spec", "llama", {"_spec": "te"}, "layers",
                           "Transformer Engine layers (fused RMSNorm+GEMM, TE linear, TE unfused attention)",
                           extra_off={"_attn": "unfused"}),
    "megatron.te_spec_gpt2": _m("megatron.te_spec_gpt2", "gpt2", {"_spec": "te"}, "layers",
                                "Transformer Engine layers (fused LayerNorm+GEMM, TE linear, TE unfused attention)",
                                extra_off={"_attn": "unfused"}),
}
