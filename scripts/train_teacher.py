"""Train the frozen teacher model used by the Liger distillation and divergence losses
(liger.loss.{kl_div,jsd,tvd,ce_tvd,fl_jsd,fl_kl_div,jsd_distill,cosine_distill}).

    CUDA_VISIBLE_DEVICES=0 python scripts/train_teacher.py    # ~20 GPU-minutes; writes $DFUZZ_WORK/models/teacher_llama32k/
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfuzz.core.data import DataStream, load_store  # noqa: E402
from dfuzz.core.models import build_model  # noqa: E402
from dfuzz.core.replica import Replica  # noqa: E402
from dfuzz.core.runner import set_determinism, step_seed  # noqa: E402
from dfuzz.core.switchboard import Behaviour  # noqa: E402
from dfuzz.core.teacher import TEACHER_CFG, teacher_dir  # noqa: E402


def main() -> None:
    cfg = TEACHER_CFG
    set_determinism(cfg)
    store = load_store("fineweb_edu/llama32k")
    torch.manual_seed(cfg.seed)
    model = build_model(cfg, store.vocab_size)
    rep = Replica("teacher", cfg, model, Behaviour(), "cuda")
    stream = DataStream(store, cfg.seq_len, cfg.batch_size, cfg.stream_seed)
    out = teacher_dir()
    out.mkdir(parents=True, exist_ok=True)
    log, t0 = [], time.time()
    for t in range(cfg.steps):
        torch.manual_seed(step_seed(cfg.seed, t))
        loss = float(rep.forward_backward(stream.batch(t, rep.device)))
        rep.unscale_()
        rep.step()
        if not math.isfinite(loss):
            raise RuntimeError(f"teacher diverged at step {t}")
        if t % 100 == 0 or t == cfg.steps - 1:
            log.append({"step": t, "loss": loss, "seconds": time.time() - t0})
            print(log[-1], flush=True)
    torch.save(rep.model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    (out / "train_log.json").write_text(json.dumps(log))
    print("saved", out)


if __name__ == "__main__":
    main()
