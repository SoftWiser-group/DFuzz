"""Did the optimization run?  The CUDA kernels ON launches that OFF does not.

A bit-identical ON trajectory has two explanations: the optimized code ran and
happens to be exact (e.g. Liger's ReLU^2 kernel), or it never ran (the patch is
a no-op, as for Liger's cross-entropy on Nemotron, or the library silently fell
back, as Megatron's masked softmax does for seq_len % 4 != 0).  Profiling one
forward/backward of ON and OFF on the same batch separates the two: an
optimization that replaces code launches kernels the reference does not.  Replica state (weights,
optimizer, scaler scale) is left untouched.
"""

from __future__ import annotations

from typing import Any

import torch


def kernel_names(rep: Any, batch: Any, seed: int) -> set[str]:
    from torch.profiler import ProfilerActivity, profile

    rep.zero_grad()
    torch.manual_seed(seed)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        rep.forward_backward(batch)
        torch.cuda.synchronize()
    rep.zero_grad()
    return {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}


def activity_probe(exp: Any) -> dict[str, Any]:
    from .runner import step_seed

    reps = {r.name: r for r in exp.replicas}
    batch = exp.stream.batch(0, exp.device)
    seed = step_seed(exp.cfg.seed, 0)
    off = kernel_names(reps["off"], batch, seed)
    on = kernel_names(reps["on"], batch, seed)
    # ``new_kernels`` is evidence of activity only one way: a change of constants (e.g. an epsilon)
    # runs the same kernels.  A bit-identical ON trajectory without new kernels is "inactive".
    return {"on_only": sorted(on - off), "off_only": sorted(off - on), "n_on": len(on), "n_off": len(off),
            "new_kernels": bool(on - off)}
