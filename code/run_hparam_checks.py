"""Three small checks on the training recipe before the main grid.

Each trains p30_mid for the usual 300M tokens with one change relative to the
current recipe, so the effect can be read off against p30_mid_s1234:

  b99     beta2 0.95 -> 0.99        (small-batch AdamW guidance)
  lrfloor cosine floor 0.1x -> 0.01x
  wu05    warmup 2% -> 5%

Everything else (data, tokens, batch, peak LR, seed) is unchanged.
"""
import json
import os
import subprocess
import sys
import time

from main_shapes import SHAPES, shape_tokens, to_model_config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_v21_4k")
RUNS = os.path.join(BASE, "runs_main")
LOGS = os.path.join(BASE, "logs")

SHAPE = "p30_mid"
CHECKS = [
    ("b99", ["--beta2", "0.99"]),
    ("lrfloor01", ["--min-lr-ratio", "0.01"]),
    ("wu05", ["--warmup", "0.05"]),
]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "hparam_checks.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    s = next(x for x in SHAPES if x["name"] == SHAPE)
    tokens = shape_tokens(s)
    for tag, extra in CHECKS:
        run = f"{SHAPE}_{tag}_s1234"
        out = os.path.join(RUNS, run)
        if os.path.exists(os.path.join(out, "summary.json")):
            log(f"skip {run}: summary exists")
            continue
        os.makedirs(out, exist_ok=True)
        cfg = to_model_config(s)
        cfg_path = os.path.join(out, "model_config.json")
        json.dump(cfg.to_dict(), open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

        per_step = s["batch"] * 512 * s["grad_accum"]
        steps = tokens // per_step
        cmd = [
            sys.executable, "train.py",
            "--data-dir", DATA,
            "--out", out,
            "--config", cfg_path,
            "--tokens", str(tokens),
            "--batch", str(s["batch"]),
            "--seq", "512",
            "--grad-accum", str(s["grad_accum"]),
            "--lr", "3e-4",
            "--lr-scale", "sqrt",
            "--eval-every", str(max(500, steps // 50)),
            "--log-every", "50",
            "--seed", "1234",
        ] + extra
        log(f"RUN {run} " + " ".join(extra))
        subprocess.run(cmd, cwd=SRC, check=True)
    log("done")


if __name__ == "__main__":
    main()
