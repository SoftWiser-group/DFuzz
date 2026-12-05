"""Benign perturbations used to build the null distribution of trajectory deviations.

The null question is: *how far would two training runs drift apart if the
operator were replaced by an alternative implementation that is exactly as
accurate as the reference, i.e. differs from it only by rounding?*

:func:`perturbed` emulates such an implementation in the Monte Carlo
Arithmetic spirit [Parker 1997; Verificarlo]: around an operator call it
multiplies the forward output, the gradient w.r.t. every floating-point input,
and (via :func:`perturb_param_grads`) the gradients of the operator's own
parameters by independent factors ``1 + s * u * xi`` with ``xi ~ U(-1, 1)``,
where ``u`` is the unit roundoff of the tensor's dtype and ``s`` a scale
(default 1).  Products are formed in float64 and rounded back to the tensor's
dtype, so each element moves by at most about one unit in the last place.

:func:`forward_replaced` builds the *structure* controls: the forward value of
the reference call is replaced by ``off + sign * (on - off)`` while gradients
keep flowing through the reference.  ``sign = +1`` everywhere gives the
optimized forward value (FWD-ON); random signs (SR) keep the per-element
magnitude of the difference but destroy any systematic direction.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Optional

import torch

UNIT_ROUNDOFF = {
    torch.float64: 2.0**-53,
    torch.float32: 2.0**-24,
    torch.bfloat16: 2.0**-8,
    torch.float16: 2.0**-11,
}


def _is_float_tensor(x: Any) -> bool:
    return isinstance(x, torch.Tensor) and x.is_floating_point()


def _tree_map(fn: Callable[[Any], Any], obj: Any) -> Any:
    if isinstance(obj, tuple) and not hasattr(obj, "_fields"):
        return tuple(_tree_map(fn, o) for o in obj)
    if isinstance(obj, list):
        return [_tree_map(fn, o) for o in obj]
    if isinstance(obj, dict) and type(obj) is dict:
        return {k: _tree_map(fn, v) for k, v in obj.items()}
    return fn(obj)


class NoiseSource:
    """Seeded generator of relative rounding-level perturbation factors.

    It never touches the global RNG, so dropout masks and data order stay
    identical between the perturbed and the unperturbed replica.

    Factors are ``1 + scale * u(dtype) * o`` with offsets ``o`` uniform in
    [-1, 1), stored in float32 and applied in float64 chunk by chunk, so that
    perturbing a large tensor (e.g. the logits gradient of a 150k vocabulary)
    needs little more memory than the tensor itself.
    """

    CHUNK = 1 << 26  # elements per float64 chunk

    def __init__(self, seed: int, device: torch.device | str, scale: float = 1.0) -> None:
        self.seed = seed
        self.scale = scale
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)

    def u(self, dtype: torch.dtype) -> float:
        return UNIT_ROUNDOFF[dtype] * self.scale

    def offsets(self, like: torch.Tensor) -> torch.Tensor:
        """float32 tensor of offsets 2 xi - 1 (xi uniform on [0, 1)) shaped like ``like``."""
        n = like.numel()
        if n <= self.CHUNK:
            xi = torch.rand(like.shape, generator=self.gen, device=like.device, dtype=torch.float64)
            return (2.0 * xi - 1.0).to(torch.float32)
        out = torch.empty(like.shape, device=like.device, dtype=torch.float32)
        flat = out.view(-1)
        for i in range(0, n, self.CHUNK):
            m = min(self.CHUNK, n - i)
            xi = torch.rand(m, generator=self.gen, device=like.device, dtype=torch.float64)
            flat[i : i + m] = (2.0 * xi - 1.0).to(torch.float32)
        return out

    def factor(self, like: torch.Tensor) -> torch.Tensor:
        """float64 tensor of factors ``1 + scale * u(dtype) * o`` shaped like ``like`` (small tensors)."""
        return 1.0 + self.u(like.dtype) * self.offsets(like).double()

    def perturb(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` times fresh factors, rounded back to ``x``'s dtype."""
        return apply_offsets(x, self.u(x.dtype), self.offsets(x))

    def signs(self, like: torch.Tensor) -> torch.Tensor:
        bits = torch.randint(0, 2, like.shape, generator=self.gen, device=like.device, dtype=torch.int8)
        return (2 * bits - 1).to(torch.float64)


def apply_offsets(x: torch.Tensor, u: float, offsets: torch.Tensor) -> torch.Tensor:
    """x * (1 + u * offsets), evaluated in float64 chunk by chunk and rounded back to x's dtype."""
    n = x.numel()
    if n <= NoiseSource.CHUNK:
        return (x.double() * (1.0 + u * offsets.double())).to(x.dtype)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    xf, of, outf = x.reshape(-1), offsets.reshape(-1), out.view(-1)
    for i in range(0, n, NoiseSource.CHUNK):
        j = min(n, i + NoiseSource.CHUNK)
        outf[i:j] = (xf[i:j].double() * (1.0 + u * of[i:j].double())).to(x.dtype)
    return out


class _ScaleForward(torch.autograd.Function):
    """y -> y * f (forward), g -> g * f (backward, exact chain rule); f = 1 + u * offsets."""

    @staticmethod
    def forward(ctx, y, u, offsets):  # noqa: D401
        ctx.u = u
        ctx.save_for_backward(offsets)
        return apply_offsets(y, u, offsets)

    @staticmethod
    def backward(ctx, g):
        (offsets,) = ctx.saved_tensors
        return apply_offsets(g, ctx.u, offsets), None, None


class _PerturbGrad(torch.autograd.Function):
    """Identity forward; the incoming gradient is multiplied by fresh factors.

    The output is a copy: a view would make in-place updates of it downstream illegal
    (Megatron's cross entropy subtracts the row maximum from its logits in place).
    """

    @staticmethod
    def forward(ctx, x, src):
        ctx.src = src
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return ctx.src.perturb(g), None


class _ReplaceValue(torch.autograd.Function):
    """Forward returns ``value``; the gradient flows unchanged to ``ref``."""

    @staticmethod
    def forward(ctx, ref, value):
        return value.clone()

    @staticmethod
    def backward(ctx, g):
        return g, None


def perturbed(fn: Callable, src: NoiseSource) -> Callable:
    """Wrap ``fn`` with rounding-level perturbations of its outputs and input gradients."""

    def on_input(a: Any) -> Any:
        if _is_float_tensor(a) and a.requires_grad and torch.is_grad_enabled():
            return _PerturbGrad.apply(a, src)
        return a

    def on_output(o: Any) -> Any:
        if _is_float_tensor(o):
            return _ScaleForward.apply(o, src.u(o.dtype), src.offsets(o))
        return o

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        args = _tree_map(on_input, args)
        kwargs = _tree_map(on_input, kwargs)
        return _tree_map(on_output, fn(*args, **kwargs))

    return wrapper


def perturb_param_grads(params: list[torch.nn.Parameter], src: NoiseSource) -> list:
    """Perturb the gradients of an operator's own parameters; returns hook handles."""
    handles = []
    for p in params:
        handles.append(p.register_hook(lambda g: src.perturb(g)))
    return handles


def forward_replaced(off_fn: Callable, on_fn: Callable, signs: Optional[NoiseSource]) -> Callable:
    """Forward value ``off + sign * (on - off)``, gradients through ``off_fn``.

    ``signs=None`` means ``sign = +1`` (FWD-ON).  ``on_fn`` is evaluated without
    gradient on cloned inputs, so in-place kernels cannot disturb the reference.
    """

    def clone_input(a: Any) -> Any:
        return a.detach().clone() if isinstance(a, torch.Tensor) else a

    @functools.wraps(off_fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        out_off = off_fn(*args, **kwargs)
        with torch.no_grad():
            out_on = on_fn(*_tree_map(clone_input, args), **_tree_map(clone_input, kwargs))

        def combine(o_off: Any, o_on: Any) -> Any:
            # Outputs the optimized call does not produce (e.g. attention weights,
            # which SDPA returns as None) keep their reference value.
            if not _is_float_tensor(o_off) or not _is_float_tensor(o_on) or o_on.shape != o_off.shape:
                return o_off
            diff = o_on.double() - o_off.detach().double()
            if signs is not None:
                diff = diff * signs.signs(diff)
            value = (o_off.detach().double() + diff).to(o_off.dtype)
            return _ReplaceValue.apply(o_off, value) if o_off.requires_grad else value

        if isinstance(out_off, (tuple, list)):
            return type(out_off)(combine(a, b) for a, b in zip(out_off, out_on))
        return combine(out_off, out_on)

    return wrapper
