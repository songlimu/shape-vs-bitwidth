"""Byte-level encoding of TinyStories.

Vocabulary is 256: one byte = one token. Read the raw UTF-8 text as bytes and
write each byte value (0-255) as a uint16 into train.bin / val.bin. No tokenizer
training is needed.

The corpus is the raw concatenation of the text; story boundaries are left as
the newline bytes already present in the file.
"""
import json
import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data_en", "raw")
OUT = os.path.join(BASE, "data_en", "tokens")

VOCAB = 256


def encode_bytes(src_path, dst_path):
    total = 0
    with open(src_path, "rb") as f, open(dst_path, "wb") as out:
        buf = bytearray()
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            # each byte 0-255 becomes a uint16 token
            arr = np.frombuffer(chunk, dtype=np.uint8).astype(np.uint16)
            out.write(arr.tobytes())
            total += len(arr)
    print(f"{dst_path}: {total} tokens (bytes)")
    return total


def main():
    os.makedirs(OUT, exist_ok=True)
    train = encode_bytes(os.path.join(RAW, "train.txt"), os.path.join(OUT, "train.bin"))
    val = encode_bytes(os.path.join(RAW, "valid.txt"), os.path.join(OUT, "val.bin"))

    base = os.path.join(BASE, "data_en").replace("\\", "/")
    meta = {
        "vocab_size": VOCAB,
        "eos_id": None,
        "tokenizer": None,
        "train_bin": f"{base}/tokens/train.bin",
        "val_bin": f"{base}/tokens/val.bin",
        "train_tokens": train,
        "val_tokens": val,
        "source": "TinyStories V2, byte-level",
        "note": "one token = one byte; vocabulary 256",
    }
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
