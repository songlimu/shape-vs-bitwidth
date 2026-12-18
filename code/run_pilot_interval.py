"""Pilot: does the literature's optimum d/L band (roughly 30-140) show up here?

Three body-aligned shapes at body = 7M, d/L = 32 / 64 / 96, trained for
5 tokens per body parameter (35M tokens) with one seed. The point is to check
the ordering (is the middle one best?) before committing to the full grid.

Output: runs_pilot/<name>_s<seed>/
"""
import json
import os
import subprocess
import sys
import time

from config import ModelConfig, count_params

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_v21_4k")
RUNS = os.path.join(BASE, "runs_pilot")
LOGS = os.path.join(BASE, "logs")

VOCAB = 4096
BODY = 7_000_000
TOKENS = 35_000_000  # 5 tokens per body parameter
SEED = 1234

SHAPES = [
    dict(name="b7_d32", n_layers=8, d_model=256, ffn_dim=925),
    dict(name="b7_d64", n_layers=5, d_model=320, ffn_dim=1202),
    dict(name="b7_d96", n_layers=4, d_model=384, ffn_dim=1220),
]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "pilot_interval.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    for s in SHAPES:
        d = s["d_model"]
        cfg = ModelConfig(
            vocab_size=VOCAB, d_model=d, n_layers=s["n_layers"],
            n_heads=d // 64, n_kv_heads=1, head_dim=64, ffn_dim=s["ffn_dim"],
            max_seq_len=512, rope_theta=10000.0, tie_embeddings=True, residual_scaled=True,
        )
        n = count_params(cfg)
        emb = VOCAB * d
        out = os.path.join(RUNS, f"{s['name']}_s{SEED}")
        if os.path.exists(os.path.join(out, "summary.json")):
            log(f"skip {s['name']}: done")
            continue
        os.makedirs(out, exist_ok=True)
        cfg_path = os.path.join(out, "model_config.json")
        json.dump(cfg.to_dict(), open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

        steps = TOKENS // 8192
        cmd = [
            sys.executable, "train.py", "--data-dir", DATA, "--out", out,
            "--config", cfg_path, "--tokens", str(TOKENS),
            "--batch", "16", "--seq", "512", "--grad-accum", "1",
            "--lr", "3e-4", "--lr-scale", "sqrt",
            "--eval-every", str(max(100, steps // 40)), "--log-every", "50",
            "--seed", str(SEED),
        ]
        log(f"RUN {s['name']} body={BODY/1e6:.1f}M total={n/1e6:.2f}M d/L={d/s['n_layers']:.0f} "
            f"emb={emb/n*100:.1f}% tokens={TOKENS/1e6:.0f}M")
        subprocess.run(cmd, cwd=SRC, check=True)
    log("done")


if __name__ == "__main__":
    main()
