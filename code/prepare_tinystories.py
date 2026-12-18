"""Build the English token stream for the TinyStories grid.

Trains a 512-token BPE on a sample of TinyStories, then encodes the train and
validation files into uint16 token streams. Vocabulary 512 keeps the tied
embedding at 1-10% of the model, so shapes can be compared on total parameters
without a body/embedding split.

Run after data_en/raw/train.txt and valid.txt are downloaded.
"""
import array
import json
import os
import tempfile

import sentencepiece as spm
from tqdm import tqdm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data_en", "raw")
OUT = os.path.join(BASE, "data_en")
VOCAB = 512
SAMPLE_BYTES = 120_000_000


def make_sample(src, dst, limit):
    with open(src, "r", encoding="utf-8", errors="replace") as f, open(dst, "w", encoding="utf-8") as g:
        n = 0
        for line in f:
            g.write(line)
            n += len(line.encode("utf-8"))
            if n >= limit:
                break
    print(f"sample: {n/1e6:.0f} MB -> {dst}")


def train_tokenizer(sample_path, out_dir, vocab_size):
    work = os.path.join(tempfile.gettempdir(), "spm_en")
    os.makedirs(work, exist_ok=True)
    sample_ascii = os.path.join(work, "sample.txt")
    with open(sample_path, "r", encoding="utf-8", errors="replace") as f, \
            open(sample_ascii, "w", encoding="utf-8") as g:
        for i, line in enumerate(f):
            if i >= 2_000_000:
                break
            g.write(line)
    model_prefix = os.path.join(work, "spm512")
    spm.SentencePieceTrainer.train(
        input=sample_ascii,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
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
    import shutil
    shutil.copyfile(model_prefix + ".model", os.path.join(out_dir, "spm.model"))
    shutil.copyfile(model_prefix + ".vocab", os.path.join(out_dir, "spm.vocab"))
    # SentencePiece cannot load from non-ASCII paths; return the temp model.
    return model_prefix + ".model"


def encode_file(sp, text_path, bin_path, eos_id):
    buf = array.array("H")
    total = 0
    with open(text_path, "r", encoding="utf-8", errors="replace") as f, open(bin_path, "wb") as fout:
        for line in tqdm(f, desc=os.path.basename(text_path)):
            line = line.strip()
            if not line or line == "<|endoftext|>":
                continue
            ids = sp.encode(line, out_type=int)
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

    sample = os.path.join(OUT, "sample.txt")
    make_sample(os.path.join(RAW, "train.txt"), sample, SAMPLE_BYTES)
    model_path = train_tokenizer(sample, tok_dir, VOCAB)
    sp = spm.SentencePieceProcessor(model_file=model_path)
    print(f"tokenizer vocab={sp.get_piece_size()} eos={sp.eos_id()}")

    train_tokens = encode_file(sp, os.path.join(RAW, "train.txt"),
                               os.path.join(bin_dir, "train.bin"), sp.eos_id())
    val_tokens = encode_file(sp, os.path.join(RAW, "valid.txt"),
                             os.path.join(bin_dir, "val.bin"), sp.eos_id())

    base = os.path.join(OUT).replace("\\", "/")
    meta = {
        "vocab_size": sp.get_piece_size(),
        "eos_id": sp.eos_id(),
        "tokenizer": f"{base}/tokenizer/spm.model",
        "train_bin": f"{base}/tokens/train.bin",
        "val_bin": f"{base}/tokens/val.bin",
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "source": "TinyStories V2",
    }
    with open(os.path.join(bin_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
