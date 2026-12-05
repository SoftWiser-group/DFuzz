"""Download one FineWeb-Edu shard and tokenize it into flat token files.

Produces ``$DFUZZ_WORK/data/fineweb_edu/<tag>/{train.bin,val.bin,meta.json}``:
documents separated by EOS, every 100th document held out for validation.
The paper uses shard 0 of ``sample/10BT`` with two tokenizers:

    python scripts/prepare_corpus.py --tokenizer TinyLlama/TinyLlama_v1.1 --tag llama32k
    python scripts/prepare_corpus.py --tokenizer Qwen/Qwen2.5-0.5B \
        --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --tag qwen2_152k     # Qwen2 instances only

The vocabulary size recorded in meta.json (and used for the models' embedding
tables) is the model configuration's, e.g. 151,936 for Qwen2.5.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

REPO = "HuggingFaceFW/fineweb-edu"


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, nargs="+", default=[0])
    ap.add_argument("--tokenizer", default="TinyLlama/TinyLlama_v1.1")
    ap.add_argument("--revision", default=None, help="pin the tokenizer revision")
    ap.add_argument("--tag", default="llama32k")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--batch-docs", type=int, default=2048)
    args = ap.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    out_dir = Path(os.environ.get("DFUZZ_WORK", "work")) / "data" / "fineweb_edu" / args.tag
    if (out_dir / "meta.json").exists():
        print("already prepared:", out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    vocab_size = AutoConfig.from_pretrained(args.tokenizer, revision=args.revision).vocab_size
    dtype = np.uint16 if vocab_size <= 2**16 else np.uint32
    eos = tok.eos_token_id

    sources = []
    n_docs = {"train": 0, "val": 0}
    n_tok = {"train": 0, "val": 0}
    files = {split: open(out_dir / f"{split}.bin", "wb") for split in ("train", "val")}
    doc_index = 0
    t0 = time.time()
    for shard in args.shards:
        rel = f"sample/10BT/{shard:03d}_00000.parquet"
        local = Path(hf_hub_download(REPO, rel, repo_type="dataset"))
        sources.append({"repo": REPO, "file": rel, "sha256": sha256_of(local)})
        for batch in pq.ParquetFile(local).iter_batches(batch_size=args.batch_docs, columns=["text"]):
            encs = tok.backend_tokenizer.encode_batch(batch.column("text").to_pylist(), add_special_tokens=False)
            buckets = {"train": [], "val": []}
            for enc in encs:
                split = "val" if doc_index % args.val_every == 0 else "train"
                buckets[split].append(np.asarray(enc.ids + [eos], dtype=dtype))
                n_docs[split] += 1
                doc_index += 1
            for split, arrs in buckets.items():
                if arrs:
                    arr = np.concatenate(arrs)
                    files[split].write(arr.tobytes())
                    n_tok[split] += arr.size
            if doc_index % (args.batch_docs * 50) < args.batch_docs:
                print(f"[{time.time() - t0:7.0f}s] docs={doc_index} tokens={n_tok}", flush=True)
    for f in files.values():
        f.close()

    meta = {"corpus": REPO, "sources": sources, "tokenizer": args.tokenizer, "tokenizer_revision": args.revision,
            "vocab_size": vocab_size, "eos_token_id": eos, "dtype": np.dtype(dtype).name,
            "val_rule": f"document_index % {args.val_every} == 0", "num_docs": n_docs, "num_tokens": n_tok}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
