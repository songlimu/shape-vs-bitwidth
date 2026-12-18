"""Subword (BPE) contrast data prep: train a byte-level BPE tokenizer on a sample
of the FineWeb-Edu byte stream and re-encode train/val into uint16 token ids.

Reads the existing byte-level files:
  data_fineweb/tokens/train.bin  (uint16, one token = one byte)
  data_fineweb/tokens/val.bin
Writes:
  data_subword/tokenizer.json
  data_subword/tokens/{train.bin,val.bin,meta.json}

train.bin is truncated to exactly TRAIN_TOKENS subword tokens (2B = 1M tier x
2000 budget). val.bin is the encoded 1GB validation slice.
"""
import argparse
import json
import os
import time

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_BYTE = os.path.join(BASE, "data_fineweb", "tokens")
OUT = os.path.join(BASE, "data_subword")
OUT_TOK = os.path.join(OUT, "tokens")

p = argparse.ArgumentParser()
p.add_argument("--vocab-size", type=int, default=1024)
p.add_argument("--train-tokens", type=int, default=2_000_000_000)
p.add_argument("--sample-mb", type=int, default=200)
p.add_argument("--chunk-mb", type=int, default=16)
p.add_argument("--threads", type=int, default=6)
args = p.parse_args()

os.makedirs(OUT_TOK, exist_ok=True)
tr = np.memmap(os.path.join(SRC_BYTE, "train.bin"), dtype=np.uint16, mode="r")
va = np.memmap(os.path.join(SRC_BYTE, "val.bin"), dtype=np.uint16, mode="r")
t0 = time.time()


def bytes_of(arr, start, n):
    return arr[start:start + n].astype(np.uint8).tobytes()


def train_tokenizer():
    tok_path = os.path.join(OUT, "tokenizer.json")
    if os.path.exists(tok_path):
        print("[tok] reuse", tok_path, flush=True)
        return Tokenizer.from_file(tok_path)
    n_samp = min(args.sample_mb * 10**6, len(tr))
    n_slices = 20
    per = n_samp // n_slices
    starts = np.linspace(1000, len(tr) - per - 1, n_slices).astype(np.int64)

    def gen():
        for s in starts:
            yield bytes_of(tr, int(s), per).decode("utf-8", errors="replace")

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size, min_frequency=2, special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(gen(), trainer=trainer, length=n_slices)
    tok.save(tok_path)
    print(f"[tok] trained vocab={tok.get_vocab_size()} on {n_samp/1e6:.0f}MB "
          f"({time.time()-t0:.0f}s)", flush=True)
    return tok


def encode_stream(tok, arr, out_path, max_tokens=None, tag=""):
    chunk = args.chunk_mb * 1024 * 1024
    out = open(out_path, "wb")
    n_tokens = 0
    pos = 0
    n_total = len(arr)
    while pos < n_total:
        if max_tokens is not None and n_tokens >= max_tokens:
            break
        b = bytes_of(arr, pos, chunk)
        pos += len(b)
        s = b.decode("utf-8", errors="replace")
        # split into ~1MB strings for encode_batch parallelism
        sub = 1_000_000
        texts = [s[i:i + sub] for i in range(0, len(s), sub)] or [""]
        encs = tok.encode_batch(texts, add_special_tokens=False)
        ids = np.concatenate([np.asarray(e.ids, dtype=np.uint16) for e in encs])
        if max_tokens is not None and n_tokens + len(ids) > max_tokens:
            ids = ids[: max_tokens - n_tokens]
        out.write(ids.tobytes())
        n_tokens += len(ids)
        if (pos // chunk) % 16 == 0:
            print(f"[enc {tag}] text={pos/1e9:.2f}GB tokens={n_tokens/1e9:.3f}B "
                  f"({time.time()-t0:.0f}s)", flush=True)
    out.close()
    print(f"[enc {tag}] DONE tokens={n_tokens} bytes={os.path.getsize(out_path)} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return n_tokens


tok = train_tokenizer()
n_tr = encode_stream(tok, tr, os.path.join(OUT_TOK, "train.bin"),
                     max_tokens=args.train_tokens, tag="train")
n_va = encode_stream(tok, va, os.path.join(OUT_TOK, "val.bin"), tag="val")
meta = {
    "vocab_size": tok.get_vocab_size(),
    "eos_id": None,
    "tokenizer": os.path.join(OUT, "tokenizer.json"),
    "dtype": "uint16",
    "train_bin": os.path.join(OUT_TOK, "train.bin"),
    "val_bin": os.path.join(OUT_TOK, "val.bin"),
    "train_tokens": int(n_tr),
    "val_tokens": int(n_va),
    "source": "FineWeb-Edu byte stream, byte-level BPE; val = encoded 1GB val slice",
}
json.dump(meta, open(os.path.join(OUT_TOK, "meta.json"), "w"), indent=2)
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
print(f"[meta] vocab={meta['vocab_size']} train={n_tr} val={n_va} "
      f"({time.time()-t0:.0f}s)", flush=True)
print("PREP_DONE", flush=True)
