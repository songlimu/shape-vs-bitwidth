"""Download + byte-level encode FineWeb-Edu (huggingface_hub + pyarrow).

No `datasets` dependency. Downloads sample-100BT shards one at a time through
HF_ENDPOINT (default https://hf-mirror.com), reads the `text` column with
pyarrow, and writes raw-text bytes as uint16 tokens. The stream writes
[0 -> VAL_AT) to train.bin, the next VAL_BYTES to val.bin (exactly the 1M
grid's validation slice), then continues train.bin up to TRAIN_BYTES so
training never sees the validation text. A sample is never split; exact sizes
can overshoot by one sample.

TOPUP=1 mode: write meta.json as soon as the 6 GB prefix + val are ready (so
training can start), keep appending to the target, and write meta_full.json at
the end. The phase runner swaps meta.json for meta_full.json after the prefix
has been used.

TOTAL_BYTES overrides the target (default 20 GB of text = 20B tokens).
"""
import hashlib
import json
import os
import shutil
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data_fineweb", "tokens")
RAW = os.path.join(BASE, "data_fineweb", "raw")  # real files, deleted after use
TRAIN_BYTES = int(os.environ.get("TOTAL_BYTES", 20_000_000_000))
TOPUP = os.environ.get("TOPUP") == "1"
VAL_BYTES = 1_000_000_000
# The 1M grid was evaluated on the 6-7 GB slice of these shards. Keep that exact
# slice as the validation set for 3M/10M too, and let the training stream skip
# it, so all scales share one val set without leakage.
VAL_AT = 6_000_000_000
EXPECTED_VAL_MD5 = "55fe0f59027c772f6d599c2eb9f72bb1"  # the 1M grid's val.bin
VOCAB = 256
REPO = "HuggingFaceFW/fineweb-edu"
SHARDS = [f"sample/100BT/000_{i:05d}.parquet" for i in range(24)]


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_meta(name, train_count, val_count, val_md5, partial):
    base = os.path.join(BASE, "data_fineweb").replace("\\", "/")
    meta = {
        "vocab_size": VOCAB,
        "eos_id": None,
        "tokenizer": None,
        "train_bin": f"{base}/tokens/train.bin",
        "val_bin": f"{base}/tokens/val.bin",
        "train_tokens": train_count,
        "val_tokens": val_count,
        "val_md5": val_md5,
        "val_md5_expected": EXPECTED_VAL_MD5,
        "source": "FineWeb-Edu sample-100BT (first shards), byte-level",
        "note": "one token = one byte; vocabulary 256; via hf-mirror",
        "partial": partial,
    }
    tmp = os.path.join(OUT, name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp, os.path.join(OUT, name))


def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RAW, exist_ok=True)
    train_path = os.path.join(OUT, "train.bin")
    val_path = os.path.join(OUT, "val.bin")
    t0 = time.time()

    train_count = 0
    val_count = 0
    done = False
    interim = False

    with open(train_path, "wb") as ft, open(val_path, "wb") as fv:
        for shard in SHARDS:
            if done:
                break
            print(f"[download] {shard}", flush=True)
            if os.environ.get("USE_MODELSCOPE") == "1":
                import subprocess
                dst = os.path.join(RAW, shard)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                url = ("https://www.modelscope.cn/datasets/%s/resolve/master/%s"
                       % (os.environ.get("MS_REPO", "AI-ModelScope/fineweb-edu"), shard))
                subprocess.run(["curl", "-sSL", "--retry", "5", "--retry-delay", "10",
                                "-C", "-", "-o", dst, url], check=True)
                p = dst
            else:
                p = hf_hub_download(REPO, shard, repo_type="dataset", local_dir=RAW)
            print(f"[encode] {shard} ({time.time()-t0:.0f}s so far)", flush=True)
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=4096):
                texts = batch.column("text").to_pylist()
                for text in texts:
                    b = (text or "").encode("utf-8", errors="replace") + b"\n"
                    n = len(b)
                    arr = np.frombuffer(b, dtype=np.uint8).astype(np.uint16)
                    blob = arr.tobytes()
                    if train_count < VAL_AT:
                        ft.write(blob)
                        train_count += n
                    elif val_count < VAL_BYTES:
                        fv.write(blob)
                        val_count += n
                        if TOPUP and not interim and val_count >= VAL_BYTES:
                            ft.flush()
                            fv.flush()
                            write_meta("meta.json", train_count, val_count,
                                       md5_file(val_path), partial=True)
                            interim = True
                            print(f"[interim] meta.json train={train_count/1e9:.2f}GB "
                                  f"val={val_count/1e9:.2f}GB", flush=True)
                    elif train_count < TRAIN_BYTES:
                        ft.write(blob)
                        train_count += n
                    else:
                        done = True
                        break
                if done:
                    break
            print(f"[progress] train={train_count/1e9:.2f}GB val={val_count/1e9:.2f}GB "
                  f"({time.time()-t0:.0f}s)", flush=True)
            # The parquet shards would otherwise pile up in the HF cache
            # (~1.8 GB each); the data disk cannot hold cache + bins together.
            try:
                os.remove(p)
            except OSError:
                pass

    got = md5_file(val_path)
    print(f"[md5] val.bin {got}", flush=True)
    if got != EXPECTED_VAL_MD5:
        print("WARNING: val.bin md5 differs from the 1M grid's slice. The new "
              "scales still share this val and the training stream still skips "
              "it, but the old 1M numbers are not directly comparable.",
              flush=True)

    if TOPUP:
        write_meta("meta_full.json", train_count, val_count, got, partial=False)
        print("[done] wrote meta_full.json; meta.json stays at the interim prefix",
              flush=True)
    else:
        write_meta("meta.json", train_count, val_count, got, partial=False)
    print(f"[done] train={train_count/1e9:.2f}GB val={val_count/1e9:.2f}GB "
          f"in {time.time()-t0:.0f}s", flush=True)
    free_gb = shutil.disk_usage(OUT).free / 1e9
    print(f"[disk] free after build: {free_gb:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
