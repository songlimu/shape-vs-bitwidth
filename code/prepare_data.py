"""Parse the Chinese corpus, train a SentencePiece tokenizer, and write token binaries."""
import argparse
import array
import glob
import json
import os
import random
import shutil
import tempfile

import sentencepiece as spm
from tqdm import tqdm


def iter_parquet_dir(dir_path):
    """Yield the text column from every parquet file in a directory."""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(dir_path, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files under {dir_path}")
    for fp in files:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=64, columns=["text"]):
            for text in batch.column("text").to_pylist():
                if text:
                    yield text


def iter_docs(path):
    """Yield text documents from a parquet dir, JSON array, JSONL, or plain text."""
    if os.path.isdir(path):
        yield from iter_parquet_dir(path)
        return
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            data = json.load(f)
            for item in data:
                if isinstance(item, str):
                    yield item
                elif isinstance(item, dict):
                    for key in ("completion", "text", "content", "document"):
                        if key in item and isinstance(item[key], str):
                            yield item[key]
                            break
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    yield line
                    continue
                if isinstance(item, str):
                    yield item
                elif isinstance(item, dict):
                    for key in ("completion", "text", "content", "document"):
                        if key in item and isinstance(item[key], str):
                            yield item[key]
                            break


def write_text(input_path, out_dir, max_chars, val_ratio, seed):
    os.makedirs(out_dir, exist_ok=True)
    train_path = os.path.join(out_dir, "train.txt")
    val_path = os.path.join(out_dir, "val.txt")
    sample_path = os.path.join(out_dir, "tokenizer_sample.txt")
    rng = random.Random(seed)
    total = 0
    n_docs = 0
    sample_chars = 0
    with open(train_path, "w", encoding="utf-8") as ftrain, open(
        val_path, "w", encoding="utf-8"
    ) as fval, open(sample_path, "w", encoding="utf-8") as fsample:
        for doc in tqdm(iter_docs(input_path), desc="parse"):
            doc = doc.strip()
            if not doc:
                continue
            # Keep only documents with some Chinese characters.
            if not any("一" <= ch <= "鿿" for ch in doc[:200]):
                continue
            target = fval if rng.random() < val_ratio else ftrain
            target.write(doc.replace("\n", " ") + "\n")
            total += len(doc)
            n_docs += 1
            if sample_chars < 40_000_000:
                fsample.write(doc.replace("\n", " ") + "\n")
                sample_chars += len(doc)
            if max_chars and total >= max_chars:
                break
    print(f"docs={n_docs} chars={total/1e6:.1f}M sample={sample_chars/1e6:.1f}M")
    return train_path, val_path, sample_path


def train_tokenizer(sample_path, out_dir, vocab_size):
    # SentencePiece is a C++ library and fails on non-ASCII paths on Windows.
    # Train in an ASCII temp directory, then copy the model back.
    work = os.path.join(tempfile.gettempdir(), "spm_work")
    os.makedirs(work, exist_ok=True)
    sample_ascii = os.path.join(work, "sample.txt")
    shutil.copyfile(sample_path, sample_ascii)
    model_prefix = os.path.join(work, "spm")
    spm.SentencePieceTrainer.train(
        input=sample_ascii,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=0.9995,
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
    shutil.copyfile(model_prefix + ".model", os.path.join(out_dir, "spm.model"))
    shutil.copyfile(model_prefix + ".vocab", os.path.join(out_dir, "spm.vocab"))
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--max-chars", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    text_dir = os.path.join(args.out_dir, "text")
    tok_dir = os.path.join(args.out_dir, "tokenizer")
    bin_dir = os.path.join(args.out_dir, "tokens")
    for d in (text_dir, tok_dir, bin_dir):
        os.makedirs(d, exist_ok=True)

    train_txt, val_txt, sample_txt = write_text(
        args.input, text_dir, args.max_chars, args.val_ratio, args.seed
    )
    model_path = train_tokenizer(sample_txt, tok_dir, args.vocab_size)
    sp = spm.SentencePieceProcessor(model_file=model_path)
    print(f"tokenizer vocab={sp.get_piece_size()} eos={sp.eos_id()}")

    encode_file(sp, train_txt, os.path.join(bin_dir, "train.bin"), sp.eos_id())
    encode_file(sp, val_txt, os.path.join(bin_dir, "val.bin"), sp.eos_id())

    meta = {
        "vocab_size": sp.get_piece_size(),
        "eos_id": sp.eos_id(),
        "tokenizer": model_path,
        "train_bin": os.path.join(bin_dir, "train.bin"),
        "val_bin": os.path.join(bin_dir, "val.bin"),
    }
    with open(os.path.join(bin_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
