"""Append more FineWeb-Edu shards to an existing 6 GB train prefix (TOPUP).

Robust against the flaky hf-mirror download: each parquet is fetched with
`curl -C -` and retried; a per-shard state file lets a crash roll back to the
shard boundary so no sample is written twice.

Usage:
    TOTAL_BYTES=20000000000 START_SHARD=5 python3 topup_append.py
"""
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import pyarrow.parquet as pq

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(BASE, "data_fineweb", "tokens")
RAW = os.path.join(BASE, "data_fineweb", "raw")
TRAIN = os.path.join(TOK, "train.bin")
VAL = os.path.join(TOK, "val.bin")
STATE = os.path.join(TOK, "topup_state.json")
TARGET = int(os.environ.get("TOTAL_BYTES", 20_000_000_000))
START = int(os.environ.get("START_SHARD", "5"))
REPO_URL = ("https://hf-mirror.com/datasets/HuggingFaceFW/fineweb-edu/"
            "resolve/main/sample/100BT/000_%05d.parquet")


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def head_size(url):
    out = subprocess.run(["curl", "-sIL", "--max-time", "25", url],
                         capture_output=True, text=True).stdout
    size = None
    for line in out.splitlines():
        if line.lower().startswith("content-length:"):
            try:
                size = int(line.split(":")[1].strip())
            except ValueError:
                pass
    return size


def fetch(index, path):
    """Chunked, resumable download (64 MB parts, per-part retry)."""
    url = REPO_URL % index
    want = head_size(url)
    if not want:
        return False
    chunk = 64 << 20
    n = (want + chunk - 1) // chunk
    parts = path + ".parts"
    os.makedirs(parts, exist_ok=True)

    # Seed part files from an existing contiguous prefix (previous attempt).
    if os.path.exists(path):
        have = os.path.getsize(path)
        with open(path, "rb") as src:
            for i in range(n):
                start = i * chunk
                if start >= have:
                    break
                end = min(start + chunk, want) - 1
                part = os.path.join(parts, f"{i:04d}")
                if os.path.exists(part) and os.path.getsize(part) == end - start + 1:
                    continue
                src.seek(start)
                with open(part, "wb") as out:
                    out.write(src.read(end - start + 1))
        os.remove(path)

    for i in range(n):
        start = i * chunk
        end = min(start + chunk, want) - 1
        part = os.path.join(parts, f"{i:04d}")
        need = end - start + 1
        ok = False
        for attempt in range(1, 7):
            if os.path.exists(part) and os.path.getsize(part) == need:
                ok = True
                break
            log(f"shard {index} chunk {i+1}/{n} attempt {attempt}")
            subprocess.run(["curl", "-L", "-r", f"{start}-{end}", "--retry", "3",
                            "--retry-delay", "3", "--connect-timeout", "25",
                            "--speed-time", "90", "--speed-limit", "2000",
                            "-o", part, url], check=False)
            if os.path.exists(part) and os.path.getsize(part) == need:
                ok = True
                break
            time.sleep(3)
        if not ok:
            log(f"shard {index} chunk {i} failed")
            return False

    with open(path, "wb") as out:
        for i in range(n):
            with open(os.path.join(parts, f"{i:04d}"), "rb") as f:
                out.write(f.read())
    got = os.path.getsize(path)
    if got != want:
        log(f"shard {index} size mismatch {got} != {want}")
        return False
    for i in range(n):
        os.remove(os.path.join(parts, f"{i:04d}"))
    os.rmdir(parts)
    return True


def write_meta(train_count, val_count):
    meta = {
        "vocab_size": 256, "eos_id": None, "tokenizer": None,
        "train_bin": TRAIN, "val_bin": VAL,
        "train_tokens": train_count, "val_tokens": val_count,
        "val_md5": md5_file(VAL),
        "source": "FineWeb-Edu sample-100BT (shards 0-7), byte-level",
        "note": "one token = one byte; TOPUP append build",
        "partial": False,
    }
    tmp = os.path.join(TOK, "meta_full.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp, os.path.join(TOK, "meta_full.json"))


def main():
    train_count = os.path.getsize(TRAIN) // 2
    val_count = os.path.getsize(VAL) // 2

    next_shard = START
    if os.path.exists(STATE):
        st = json.load(open(STATE))
        next_shard = st["next_shard"]
        train_count = st["train_count_at_start"]
        with open(TRAIN, "r+b") as f:
            f.truncate(train_count * 2)
        log(f"resume: truncate train to {train_count/1e9:.3f} GB, "
            f"next shard {next_shard}")
    else:
        log(f"start: train={train_count/1e9:.3f} GB val={val_count/1e9:.3f} GB, "
            f"shard {next_shard}")

    os.makedirs(RAW, exist_ok=True)
    for index in range(next_shard, 24):
        if train_count >= TARGET:
            break
        state = {"next_shard": index, "train_count_at_start": train_count}
        json.dump(state, open(STATE, "w"))
        rel = f"sample/100BT/000_{index:05d}.parquet"
        path = os.path.join(RAW, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not fetch(index, path):
            log(f"shard {index} download failed; abort")
            return 1
        log(f"encode shard {index}")
        pf = pq.ParquetFile(path)
        with open(TRAIN, "ab") as ft:
            for batch in pf.iter_batches(batch_size=4096):
                for text in batch.column("text").to_pylist():
                    if train_count >= TARGET:
                        break
                    b = (text or "").encode("utf-8", errors="replace") + b"\n"
                    ft.write(np.frombuffer(b, dtype=np.uint8).astype(np.uint16).tobytes())
                    train_count += len(b)
                else:
                    continue
                break
        os.remove(path)
        json.dump({"next_shard": index + 1,
                   "train_count_at_start": train_count}, open(STATE, "w"))
        log(f"shard {index} done: train={train_count/1e9:.3f} GB")

    write_meta(train_count, val_count)
    log(f"meta_full written: train={train_count/1e9:.3f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
