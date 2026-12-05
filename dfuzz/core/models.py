"""Model factories (HuggingFace Transformers implementations as the reference)."""

from __future__ import annotations

import torch
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    GemmaConfig,
    GemmaForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    GraniteConfig,
    GraniteForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    NemotronConfig,
    NemotronForCausalLM,
    Olmo2Config,
    Olmo2ForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from .config import TrainConfig


def hf_config(cfg: TrainConfig, vocab_size: int):
    max_pos = max(cfg.seq_len, 2048)
    if cfg.family == "llama":
        conf = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.ffn_size,
            num_hidden_layers=cfg.num_layers,
            num_attention_heads=cfg.num_heads,
            num_key_value_heads=cfg.kv_heads,
            head_dim=cfg.dim_per_head,
            hidden_act="silu",
            max_position_embeddings=max_pos,
            initializer_range=cfg.init_std,
            rms_norm_eps=cfg.norm_eps,
            use_cache=False,
            tie_word_embeddings=cfg.tie_embeddings,
            rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
            attention_dropout=cfg.dropout,
        )
    elif cfg.family == "gemma":
        conf = GemmaConfig(
            vocab_size=vocab_size,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.ffn_size,
            num_hidden_layers=cfg.num_layers,
            num_attention_heads=cfg.num_heads,
            num_key_value_heads=cfg.kv_heads,
            head_dim=cfg.dim_per_head,
            hidden_act="gelu_pytorch_tanh",
            max_position_embeddings=max_pos,
            initializer_range=cfg.init_std,
            rms_norm_eps=cfg.norm_eps,
            use_cache=False,
            tie_word_embeddings=cfg.tie_embeddings,
            rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
            attention_dropout=cfg.dropout,
        )
    elif cfg.family == "gpt2":
        conf = GPT2Config(
            vocab_size=vocab_size,
            n_positions=max_pos,
            n_embd=cfg.hidden_size,
            n_layer=cfg.num_layers,
            n_head=cfg.num_heads,
            n_inner=cfg.ffn_size,
            activation_function="gelu",  # exact GeLU (erf)
            resid_pdrop=cfg.dropout,
            embd_pdrop=cfg.dropout,
            attn_pdrop=cfg.dropout,
            layer_norm_epsilon=cfg.norm_eps,
            initializer_range=cfg.init_std,
            use_cache=False,
            tie_word_embeddings=cfg.tie_embeddings,
        )
    elif cfg.family == "qwen3":
        conf = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.ffn_size,
            num_hidden_layers=cfg.num_layers,
            num_attention_heads=cfg.num_heads,
            num_key_value_heads=cfg.kv_heads,
            head_dim=cfg.dim_per_head,
            hidden_act="silu",
            max_position_embeddings=max_pos,
            initializer_range=cfg.init_std,
            rms_norm_eps=cfg.norm_eps,
            use_cache=False,
            tie_word_embeddings=cfg.tie_embeddings,
            rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
            attention_dropout=cfg.dropout,
        )
    elif cfg.family == "gemma3":
        conf = Gemma3TextConfig(
            vocab_size=vocab_size,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.ffn_size,
            num_hidden_layers=cfg.num_layers,
            num_attention_heads=cfg.num_heads,
            num_key_value_heads=cfg.kv_heads,
            head_dim=cfg.dim_per_head,
            hidden_activation="gelu_pytorch_tanh",
            max_position_embeddings=max_pos,
            initializer_range=cfg.init_std,
            rms_norm_eps=cfg.norm_eps,
            use_cache=False,
            tie_word_embeddings=cfg.tie_embeddings,
            query_pre_attn_scalar=cfg.dim_per_head,
            attention_dropout=cfg.dropout,
        )
    elif cfg.family in _MORE:
        if cfg.family in _NO_HEAD_DIM and cfg.head_dim and cfg.head_dim != cfg.hidden_size // cfg.num_heads:
            raise ValueError(f"{cfg.family} derives head_dim from hidden_size / num_heads")
        conf = _MORE[cfg.family](cfg, vocab_size, max_pos)
    else:  # pragma: no cover - guarded by TrainConfig
        raise ValueError(cfg.family)
    conf._attn_implementation = cfg.attn_impl
    return conf


def _common(cfg: TrainConfig, vocab_size: int, max_pos: int) -> dict:
    return dict(vocab_size=vocab_size, hidden_size=cfg.hidden_size, intermediate_size=cfg.ffn_size,
                num_hidden_layers=cfg.num_layers, num_attention_heads=cfg.num_heads,
                num_key_value_heads=cfg.kv_heads, max_position_embeddings=max_pos, initializer_range=cfg.init_std,
                use_cache=False, tie_word_embeddings=cfg.tie_embeddings,
                rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta}, attention_dropout=cfg.dropout,
                pad_token_id=None, bos_token_id=None, eos_token_id=None)  # family defaults lie outside our vocab


def _gemma2(cfg, vocab_size, max_pos):
    # Final-logit soft-capping as in released Gemma 2 models (Liger's fused loss implements it);
    # attention soft-capping off so that SDPA can be used.
    return Gemma2Config(**_common(cfg, vocab_size, max_pos), head_dim=cfg.dim_per_head,
                        hidden_activation="gelu_pytorch_tanh", rms_norm_eps=cfg.norm_eps,
                        query_pre_attn_scalar=cfg.dim_per_head, final_logit_softcapping=30.0,
                        attn_logit_softcapping=None)


def _granite(cfg, vocab_size, max_pos):
    # muP-style multipliers of the released Granite 3 models.
    return GraniteConfig(**_common(cfg, vocab_size, max_pos), hidden_act="silu", rms_norm_eps=cfg.norm_eps,
                         embedding_multiplier=12.0, logits_scaling=8.0, residual_multiplier=0.22,
                         attention_multiplier=1.0 / cfg.dim_per_head)


def _phi3(cfg, vocab_size, max_pos):
    c = _common(cfg, vocab_size, max_pos)
    c.pop("attention_dropout")
    return Phi3Config(**c, hidden_act="silu", rms_norm_eps=cfg.norm_eps, resid_pdrop=cfg.dropout,
                      embd_pdrop=cfg.dropout, attention_dropout=cfg.dropout, original_max_position_embeddings=max_pos)


def _qwen3_moe(cfg, vocab_size, max_pos):
    moe = max(64, ((cfg.ffn_size // 4 + 63) // 64) * 64)
    return Qwen3MoeConfig(**_common(cfg, vocab_size, max_pos), hidden_act="silu", rms_norm_eps=cfg.norm_eps,
                          num_experts=8, num_experts_per_tok=2, moe_intermediate_size=moe, norm_topk_prob=True,
                          decoder_sparse_step=1, mlp_only_layers=[])


def _nemotron(cfg, vocab_size, max_pos):
    c = _common(cfg, vocab_size, max_pos)
    c["rope_parameters"]["partial_rotary_factor"] = 0.5
    return NemotronConfig(**c, head_dim=cfg.dim_per_head, hidden_act="relu2", norm_eps=cfg.norm_eps)


def _olmo2(cfg, vocab_size, max_pos):
    return Olmo2Config(**_common(cfg, vocab_size, max_pos), hidden_act="silu", rms_norm_eps=cfg.norm_eps)


_MORE = {"gemma2": _gemma2, "granite": _granite, "phi3": _phi3, "qwen3_moe": _qwen3_moe, "nemotron": _nemotron,
         "olmo2": _olmo2}
_NO_HEAD_DIM = ("granite", "phi3", "qwen3_moe", "olmo2")


_CLASSES = {"llama": LlamaForCausalLM, "gemma": GemmaForCausalLM, "gpt2": GPT2LMHeadModel,
            "qwen3": Qwen3ForCausalLM, "gemma3": Gemma3ForCausalLM, "gemma2": Gemma2ForCausalLM,
            "granite": GraniteForCausalLM, "phi3": Phi3ForCausalLM, "qwen3_moe": Qwen3MoeForCausalLM,
            "nemotron": NemotronForCausalLM, "olmo2": Olmo2ForCausalLM}


def _extension_config(family, cfg, vocab_size, max_pos):
    """Configurations of the Qwen2, Mistral, Mixtral, GLM-4 and SmolLM3 families."""
    import transformers
    label = {"qwen2":"Qwen2", "mistral":"Mistral", "mixtral":"Mixtral",
             "glm4":"Glm4", "smollm3":"SmolLM3"}[family]
    values = _common(cfg, vocab_size, max_pos)
    values.update(head_dim=cfg.dim_per_head, rms_norm_eps=cfg.norm_eps, hidden_act="silu")
    if family == "mixtral":
        values.update(num_local_experts=8, num_experts_per_tok=2)
    return getattr(transformers, label+"Config")(**values)


def _extension_model(label, conf):
    import transformers
    return getattr(transformers, label+"ForCausalLM")(conf)


# These classes are looked up lazily: older Transformers versions (e.g. in the NGC container) lack them.
for _family, _label in {"qwen2":"Qwen2", "mistral":"Mistral", "mixtral":"Mixtral",
                         "glm4":"Glm4", "smollm3":"SmolLM3"}.items():
    _MORE[_family] = lambda cfg, vocab, max_pos, family=_family: _extension_config(family, cfg, vocab, max_pos)
    _CLASSES[_family] = lambda conf, label=_label: _extension_model(label, conf)


def build_model(cfg: TrainConfig, vocab_size: int, device: str | None = None) -> torch.nn.Module:
    """Build a model in float32.

    With ``device=None`` the model is randomly initialized on CPU from the
    global RNG.  With ``device="meta"`` only the structure is created; callers
    then allocate it with ``to_empty`` and copy weights from a base model (see
    :func:`clone_from`), which is how identical replicas are produced.
    """
    if cfg.pretrained:
        raise NotImplementedError("DFuzz trains models from a seeded random initialization")
    if device == "meta":
        with torch.device("meta"):
            model = _CLASSES[cfg.family](hf_config(cfg, vocab_size))
    else:
        model = _CLASSES[cfg.family](hf_config(cfg, vocab_size))
    model.train()
    return model


@torch.no_grad()
def clone_from(base: torch.nn.Module, cfg: TrainConfig, vocab_size: int, device: torch.device | str) -> torch.nn.Module:
    """A replica of ``base`` on ``device``: same parameters *and* buffers, bit for bit.

    Buffers include non-persistent ones (e.g. RoPE frequency tables), which a
    state-dict copy would miss.
    """
    model = build_model(cfg, vocab_size, device="meta").to_empty(device=device)
    # to_empty() materialises every module's parameter separately, which breaks
    # weight tying (embeddings <-> LM head); re-tie as HF does after init.
    if (cfg.tie_embeddings or getattr(model.config, "tie_word_embeddings", False)) and hasattr(model, "tie_weights"):
        model.tie_weights()
    src_p = dict(base.named_parameters())
    src_b = dict(base.named_buffers())
    for name, p in model.named_parameters():
        p.copy_(src_p[name])
    for name, b in model.named_buffers():
        b.copy_(src_b[name])
    if set(src_p) != {n for n, _ in model.named_parameters()} or set(src_b) != {n for n, _ in model.named_buffers()}:
        raise RuntimeError("replica structure differs from base model")
    return model


def num_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
