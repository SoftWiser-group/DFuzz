"""Standalone Liger operators (LayerNorm, Softmax, fused add + RMSNorm) and combined switches.

Standalone operators have no model-level enable API, so each one is hosted in a
native, trainable Transformers model: the documented Liger function replaces just
the corresponding computation, and OFF remains the native Transformers code.
"""
from __future__ import annotations
import types
import torch
from .base import Subject, Role, wrap_module_forward, install_global_null
from .liger import LigerSubject
from ..core.perturb import perturbed, perturb_param_grads


def clone_function(fn, **globals_updates):
    result = types.FunctionType(fn.__code__, {**fn.__globals__, **globals_updates}, fn.__name__, fn.__defaults__, fn.__closure__)
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


def install_softmax(model, core):
    """Keep HF attention verbatim, replacing only its explicit softmax call."""
    from transformers.models.llama import modeling_llama as llama
    proxy = types.SimpleNamespace(functional=types.SimpleNamespace(
        softmax=core, dropout=torch.nn.functional.dropout))
    eager = clone_function(llama.eager_attention_forward, nn=proxy)
    for module in model.modules():
        if isinstance(module, llama.LlamaAttention):
            forward = clone_function(type(module).forward, eager_attention_forward=eager)
            module.forward = types.MethodType(forward, module)


def install_add_norm(model, factory):
    """Fuse residual addition and the following post-attention RMSNorm only."""
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer
    for layer in model.modules():
        if not isinstance(layer, LlamaDecoderLayer):
            continue
        core = factory(layer.post_attention_layernorm)
        def forward(self, hidden_states, attention_mask=None, position_ids=None,
                    past_key_values=None, use_cache=False, position_embeddings=None, _core=core, **kwargs):
            residual = hidden_states
            x = self.input_layernorm(hidden_states)
            x, _ = self.self_attn(hidden_states=x, attention_mask=attention_mask,
                                 position_ids=position_ids, past_key_values=past_key_values,
                                 use_cache=use_cache, position_embeddings=position_embeddings, **kwargs)
            x, residual = _core(x, residual)
            return residual + self.mlp(x)
        layer.forward = types.MethodType(forward, layer)


class StandaloneLiger(Subject):
    framework = 'liger'
    supports_forward_controls = False
    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.name = 'liger.kernel.' + operation
        self.family = 'gpt2' if operation == 'layer_norm' else 'llama'

    def adapt_config(self, cfg):
        cfg = super().adapt_config(cfg)
        return cfg.replace(attn_impl='eager') if self.operation == 'softmax' else cfg

    def setup_process(self, sample_model):
        pass

    def prepare(self, model, role, noise):
        if role.kind in ('off', 'ref'):
            return
        if self.operation == 'layer_norm':
            from liger_kernel.functional import layer_norm
            for module in model.modules():
                if isinstance(module, torch.nn.LayerNorm):
                    def on(x, m=module):
                        return layer_norm(x, m.weight, m.bias, m.eps)
                    wrap_module_forward(module, role, noise, on)
        elif self.operation == 'softmax':
            from liger_kernel.transformers.softmax import LigerSoftmax
            def on(x, dim=-1, dtype=None):
                assert dim == -1
                return LigerSoftmax()(x.to(dtype) if dtype is not None else x)
            core = on if role.kind == 'on' else perturbed(torch.nn.functional.softmax, noise)
            install_softmax(model, core)
        else:
            from liger_kernel.ops import LigerFusedAddRMSNormFunction
            def factory(norm):
                if role.kind == 'on':
                    return lambda x, residual: LigerFusedAddRMSNormFunction.apply(
                        x, residual, norm.weight, norm.variance_epsilon, 0., 'llama', False)
                def off(x, residual):
                    summed = residual + x
                    return norm(summed), summed
                norm._dfuzz_hooks = perturb_param_grads(list(norm.parameters(recurse=False)), noise)
                return perturbed(off, noise)
            install_add_norm(model, factory)

    def describe(self):
        return {**super().describe(), 'operation': self.operation, 'host': self.family,
                'scope': 'standalone official operator inserted into native model'}


class CombinedLiger(LigerSubject):
    supports_forward_controls = False
    def __init__(self, mode):
        super().__init__('liger.llama.all_' + mode, 'llama', 'apply_liger_kernel_to_llama',
                         dict(rope=True, rms_norm=True, swiglu=True, fused_linear_cross_entropy=True),
                         supports_forward_controls=False)
        self.combination = mode

    def prepare(self, model, role, noise):
        if role.kind == 'null' and self.combination == 'compile':
            install_global_null(model, noise)
        else:
            super().prepare(model, role, noise)

    def make_replica(self, exp, role, noise, trainable):
        rep = (Subject.make_replica(self, exp, role, noise, trainable)
               if role.kind == 'null' and self.combination == 'compile'
               else super().make_replica(exp, role, noise, trainable))
        if role.kind == 'on':
            if self.combination == 'compile':
                rep.model.forward = torch.compile(rep.model.forward)
            else:
                rep.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        return rep


SUBJECTS = {
    **{'liger.kernel.' + op: (lambda op=op: StandaloneLiger(op))
       for op in ('layer_norm', 'softmax', 'fused_add_rms_norm')},
    **{'liger.llama.all_' + mode: (lambda mode=mode: CombinedLiger(mode))
       for mode in ('compile', 'checkpoint')},
}
