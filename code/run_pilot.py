"""Run the pilot end to end: wait for corpus, prepare data, train 3 shapes, quantize."""
import json
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
RAW = os.path.join(BASE, "data", "raw", "wikipedia-cn.json")
DATA = os.path.join(BASE, "data")
TOKENS = os.path.join(DATA, "tokens")
RUNS = os.path.join(BASE, "runs")
RESULTS = os.path.join(BASE, "results")
LOGS = os.path.join(BASE, "logs")
PY = sys.executable
CORPUS_SIZE = 524_489_333

for d in (RUNS, RESULTS, LOGS):
    os.makedirs(d, exist_ok=True)


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOGS, "pilot.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd):
    log("RUN " + " ".join(cmd))
    subprocess.run(cmd, cwd=SRC, check=True)


def wait_for_corpus(timeout_s=3 * 3600):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        size = os.path.getsize(RAW) if os.path.exists(RAW) else 0
        if size >= CORPUS_SIZE:
            log(f"corpus ready: {size} bytes")
            return
        log(f"waiting corpus: {size}/{CORPUS_SIZE}")
        time.sleep(60)
    raise RuntimeError("corpus download timed out")


def main():
    wait_for_corpus()

    meta_path = os.path.join(DATA, "tokens", "meta.json")
    if not os.path.exists(meta_path):
        run(
            [
                PY,
                "prepare_data.py",
                "--input",
                RAW,
                "--out-dir",
                DATA,
                "--vocab-size",
                "16384",
                "--max-chars",
                "400000000",
            ]
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    train_bin = meta["train_bin"]
    train_tokens = os.path.getsize(train_bin) // 2
    log(f"tokenizer vocab={meta['vocab_size']} train_tokens={train_tokens}")

    shapes = [(16.0, "shape16"), (32.0, "shape32"), (64.0, "shape64")]
    tokens = 150_000_000

    for aspect, name in shapes:
        out = os.path.join(RUNS, name)
        summary_path = os.path.join(out, "summary.json")
        ckpt_path = os.path.join(out, "ckpt.pt")
        if os.path.exists(summary_path):
            log(f"skip training {name}, summary exists")
            continue
        cmd = [
            PY,
            "train.py",
            "--data-dir",
            TOKENS,
            "--out",
            out,
            "--target-params",
            "50000000",
            "--aspect",
            str(aspect),
            "--mlp-ratio",
            "3.5",
            "--tokens",
            str(tokens),
            "--batch",
            "16",
            "--seq",
            "512",
            "--lr",
            "3e-4",
            "--lr-scale",
            "sqrt",
            "--eval-every",
            "500",
            "--log-every",
            "50",
            "--seed",
            "1234",
        ]
        if os.path.exists(ckpt_path):
            cmd += ["--resume", ckpt_path]
            log(f"resume training {name} from {ckpt_path}")
        run(cmd)

    bits_list = [16, 8, 4, 3, 2]
    for aspect, name in shapes:
        ckpt = os.path.join(RUNS, name, "ckpt.pt")
        if not os.path.exists(ckpt):
            log(f"missing checkpoint {ckpt}, skip quantization")
            continue
        for bits in bits_list:
            out_dir = os.path.join(RESULTS, name)
            target = os.path.join(out_dir, f"quant_b{bits}_e8_g128.json")
            if os.path.exists(target):
                log(f"skip quant {name} b{bits}")
                continue
            run(
                [
                    PY,
                    "quantize.py",
                    "--ckpt",
                    ckpt,
                    "--data-dir",
                    DATA,
                    "--out",
                    out_dir,
                    "--body-bits",
                    str(bits),
                    "--embed-bits",
                    "8",
                    "--group-size",
                    "128",
                ]
            )
        # Isolate embedding effect at 4-bit body.
        target = os.path.join(out_dir, "quant_b4_e16_g128.json")
        if not os.path.exists(target):
            run(
                [
                    PY,
                    "quantize.py",
                    "--ckpt",
                    ckpt,
                    "--data-dir",
                    DATA,
                    "--out",
                    out_dir,
                    "--body-bits",
                    "4",
                    "--embed-bits",
                    "16",
                    "--group-size",
                    "128",
                ]
            )

    summary = []
    for _, name in shapes:
        for path in sorted((os.path.join(RESULTS, name) for _ in [0])):
            if not os.path.isdir(path):
                continue
            for fn in sorted(os.listdir(path)):
                if fn.endswith(".json"):
                    with open(os.path.join(path, fn), "r", encoding="utf-8") as f:
                        item = json.load(f)
                    item["shape"] = name
                    item["result_file"] = fn
                    summary.append(item)
    with open(os.path.join(RESULTS, "pilot_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(f"pilot done, {len(summary)} result files")


if __name__ == "__main__":
    main()
