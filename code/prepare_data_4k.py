"""Rebuild the token stream with a 4k vocabulary.

The 16k tokenizer makes the tied embedding dominate small models: at 1M total
parameters a width of 128 already needs 2.1M embedding parameters, which is
impossible. A 4k vocabulary shrinks the embedding by 4x so the scale axis can
start at 1M.

Reuses the text already extracted in data_v21/text, so no parquet re-reading:
trains a new SentencePiece on the existing sample, then re-encodes the same
train/val splits into data_v21_4k/tokens.
"""
import array
import json
import os
import shutil
import tempfile

import sentencepiece as spm
from tqdm import tqdm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_TEXT = os.path.join(BASE, "data_v21", "text")
OUT = os.path.join(BASE, "data_v21_4k")
VOCAB = 4096


def train_tokenizer(sample_path, out_dir, vocab_size):
    # SentencePiece fails on non-ASCII paths on Windows; train in temp.
    work = os.path.join(tempfile.gettempdir(), "spm_work4k")
    os.makedirs(work, exist_ok=True)
    sample_ascii = os.path.join(work, "sample.txt")
    shutil.copyfile(sample_path, sample_ascii)
    model_prefix = os.path.join(work, "spm4k")
    spm.SentencePieceTrainer.train(
        input=sample_ascii,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=0.999,
        byte_fallback=True,
        bos_id=1,
        eos_id=2,
        pad_id=0,
        unk_id=3,
        num_threads=os.cpu_count() or 4,
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
        max_sentence_length=8192,
    )
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(model_prefix + ".model", os.path.join(out_dir, "spm.model"))
    shutil.copyfile(model_prefix + ".vocab", os.path.join(out_dir, "spm.vocab"))
    # Return the temp path: SentencePiece's C++ loader cannot open the
    # project path because it contains non-ASCII characters.
    return model_prefix + ".model"


def encode_file(sp, text_path, bin_path, eos_id):
    buf = array.array("H")
    total = 0
    with open(text_path, "r", encoding="utf-8") as f, open(bin_path, "wb") as fout:
        for line in tqdm(f, desc=os.path.basename(text_path)):
            ids = sp.encode(line.strip(), out_type=int)
            if not ids:
                continue
            buf.extend(ids)
            buf.append(eos_id)
            total += len(ids) + 1
            if len(buf) > 5_000_000:
                buf.tofile(fout)
                buf = array.array("H")
        if buf:
            buf.tofile(fout)
    print(f"{bin_path}: {total/1e6:.1f}M tokens")
    return total


def main():
    tok_dir = os.path.join(OUT, "tokenizer")
    bin_dir = os.path.join(OUT, "tokens")
    os.makedirs(bin_dir, exist_ok=True)

    sample = os.path.join(SRC_TEXT, "tokenizer_sample.txt")
    model_path = train_tokenizer(sample, tok_dir, VOCAB)
    sp = spm.SentencePieceProcessor(model_file=model_path)
    print(f"tokenizer vocab={sp.get_piece_size()} eos={sp.eos_id()}")

    train_tokens = encode_file(sp, os.path.join(SRC_TEXT, "train.txt"),
                               os.path.join(bin_dir, "train.bin"), sp.eos_id())
    val_tokens = encode_file(sp, os.path.join(SRC_TEXT, "val.txt"),
                             os.path.join(bin_dir, "val.bin"), sp.eos_id())

    meta = {
        "vocab_size": sp.get_piece_size(),
        "eos_id": sp.eos_id(),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "source": "data_v21/text (same splits as the 16k build)",
        "note": "4k vocab rebuild for the 1M-scale axis; not comparable with data_v21",
    }
    with open(os.path.join(bin_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
