"""Evaluate every bit-width for every trained main-experiment run.

Each checkpoint is loaded once. FP16 is evaluated first, then the pristine
weights are restored before each quantized config. All configs use the full
validation set with fixed, non-overlapping windows, so every number is paired.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

from config import ModelConfig
from main_shapes import SHAPES
from model import TinyLM
from quantize import (
    build_eval_index,
    evaluate_windows,
    load_val,
    model_size_mb,
    quantize_model,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs_main")
OUT = os.path.join(BASE, "results_main")
DATA = os.path.join(BASE, "data_v21_4k")
LOGS = os.path.join(BASE, "logs")

CONFIGS = [
    # primary: uniform bit-width (body and embedding at the same b)
    (16, 16), (8, 8), (4, 4), (3, 3), (2, 2),
    # secondary: deployment mix (body b, embedding 8)
    (16, 8), (6, 8), (4, 8), (3, 8), (2, 8), (4, 16),
]
GROUP = 128
BATCH, SEQ = 16, 512
SEED = 20261127


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "eval_main.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="*", type=int, default=[1234])
    p.add_argument("--shapes", nargs="*", default=None)
    p.add_argument("--runs-dir", default=RUNS, help="directory holding the run checkpoints")
    p.add_argument("--data-dir", default=DATA, help="token directory matching the checkpoint vocabulary")
    p.add_argument("--run-names", nargs="*", default=None, help="explicit run dir names, bypassing the shape table")
    p.add_argument("--out-dir", default=OUT, help="where per-config json and the summary are written")
    args = p.parse_args()

    selected = [s for s in SHAPES if not args.shapes or s["name"] in args.shapes]
    val = load_val(args.data_dir)
    eval_idx = build_eval_index(len(val), BATCH, SEQ, mode="full", seed=SEED)
    log(f"val tokens={len(val)} windows={eval_idx.shape[0]} eval tokens={eval_idx.size}")

    if args.run_names:
        pairs = []
        for rn in args.run_names:
            shape, _, seed_s = rn.rpartition("_s")
            pairs.append(({"name": shape, "tier": 0}, int(seed_s)))
    else:
        pairs = [(s, seed) for s in selected for seed in args.seeds]

    rows = []
    for s, seed in pairs:
        run = f"{s['name']}_s{seed}"
        ckpt_path = os.path.join(args.runs_dir, run, "ckpt.pt")
        if not os.path.exists(ckpt_path):
            log(f"missing {ckpt_path}")
            continue

        ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        cfg = ModelConfig(**ckpt["config"])
        model = TinyLM(cfg).to("cuda")
        model.load_state_dict(ckpt["model"])
        model.eval()
        pristine = {k: v.detach().clone() for k, v in model.state_dict().items()}
        params = sum(p.numel() for p in model.parameters())

        t0 = time.time()
        win_fp = evaluate_windows(model, val, eval_idx, "cuda")
        loss_fp = float(win_fp.mean())
        log(f"{run} fp16 loss={loss_fp:.6f} ({time.time()-t0:.1f}s)")

        out_dir = os.path.join(OUT, run)
        os.makedirs(out_dir, exist_ok=True)
        for body_bits, embed_bits in CONFIGS:
            t0 = time.time()
            model.load_state_dict(pristine)
            quantize_model(model, body_bits, embed_bits, GROUP)
            if body_bits >= 16 and embed_bits >= 16:
                win = win_fp
            else:
                win = evaluate_windows(model, val, eval_idx, "cuda")
            loss = float(win.mean())
            size_mb, _ = model_size_mb(model, body_bits, embed_bits)
            result = {
                "tier": s["tier"],
                "shape": s["name"],
                "seed": seed,
                "config": cfg.to_dict(),
                "params": params,
                "n_layers": cfg.n_layers,
                "d_model": cfg.d_model,
                "ffn_dim": cfg.ffn_dim,
                "d_over_L": cfg.d_model / cfg.n_layers,
                "mlp_ratio": cfg.ffn_dim / cfg.d_model,
                "body_bits": body_bits,
                "embed_bits": embed_bits,
                "group_size": GROUP,
                "val_loss": loss,
                "val_ppl": math.exp(loss),
                "delta_loss": loss - loss_fp,
                "size_mb": size_mb,
                "eval_mode": "full",
                "eval_seed": SEED,
                "eval_batches": int(eval_idx.shape[0]),
                "eval_tokens": int(eval_idx.size),
                "fp16_val_loss": loss_fp,
                "window_losses": [round(float(x), 6) for x in win],
            }
            fn = f"quant_b{body_bits}_e{embed_bits}_g{GROUP}.json"
            with open(os.path.join(out_dir, fn), "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            rows.append(result)
            log(
                f"{run} b{body_bits}/e{embed_bits} loss={loss:.6f} "
                f"delta={loss-loss_fp:+.6f} size={size_mb:.2f}MB ({time.time()-t0:.1f}s)"
            )

        del pristine, model, ckpt
        torch.cuda.empty_cache()

    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "eval_summary.json")
    merged = {}
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            for r in json.load(f):
                merged[(r["shape"], r["seed"], r["body_bits"], r["embed_bits"])] = r
    for r in rows:
        merged[(r["shape"], r["seed"], r["body_bits"], r["embed_bits"])] = r
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(list(merged.values()), f, ensure_ascii=False, indent=2)
    log(f"done, {len(rows)} rows this pass, {len(merged)} total")


if __name__ == "__main__":
    sys.exit(main())
