"""Batch-evaluate every checkpoint of the English grid at 8/4/3/2 bits.

Uses a fixed subset of the validation set (EVAL_ITERS windows) shared by all
configs, so losses are paired at the window level. Writes one json per
(config, bit-width) plus a merged eval_summary.json.

Usage:
    python eval_en.py --shapes e1_d32 --budgets 20 2000 --seeds 1234 1235
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from config import ModelConfig
from en_shapes import SHAPES
from model import TinyLM
from quantize import (
    build_eval_index,
    evaluate_windows,
    load_val,
    model_size_mb,
    quantize_model,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs_en")
OUT = os.path.join(BASE, "results_en")
DATA = os.path.join(BASE, "data_fineweb")

BITS = [8, 4, 3, 2]        # uniform body+embed
GROUP = 128
BATCH, SEQ = 16, 512
EVAL_ITERS = 2000          # 2000 x 16 x 512 = 16.4M tokens, fixed for all
EVAL_SEED = 20261127


def log(msg):
    print(msg, flush=True)


def iter_runs(shapes, budgets, seeds, lr_mults=(1.0,)):
    for s in SHAPES:
        if shapes and s["name"] not in shapes:
            continue
        for budget in budgets:
            for mult in lr_mults:
                tag = "" if mult == 1.0 else f"_lr{mult:g}"
                for seed in seeds:
                    run = f"{s['name']}_b{budget:g}{tag}_s{seed}"
                    ckpt = os.path.join(RUNS, run, "ckpt.pt")
                    if os.path.exists(ckpt):
                        yield run, s, budget, seed, ckpt, mult


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=None)
    p.add_argument("--budgets", nargs="*", type=float, default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=[1234, 1235, 1236])
    p.add_argument("--lr-mult", nargs="*", type=float, default=[1.0],
                   help="run-name lr tags to evaluate (1.0 = no tag)")
    p.add_argument("--data-dir", default=DATA)
    p.add_argument("--runs-dir", default=RUNS)
    p.add_argument("--out-dir", default=OUT)
    p.add_argument("--layout", choices=["flat", "row"], default="flat",
                   help="量化分组：flat=展平后每 128 个一组；row=按输出行沿输入维分组")
    p.add_argument("--eval-seed", type=int, default=EVAL_SEED,
                   help="window sampling seed (default = main eval seed)")
    p.add_argument("--exclude-eval-seed", type=int, default=None,
                   help="if set, exclude the windows sampled with this seed "
                        "(disjoint holdout windows)")
    args = p.parse_args()

    val = load_val(args.data_dir)
    n_win = max((len(val) - 1) // (BATCH * SEQ), 1)
    all_idx = np.arange(n_win * BATCH * SEQ, dtype=np.int64).reshape(n_win, BATCH, SEQ)
    rng = np.random.default_rng(args.eval_seed)
    if args.exclude_eval_seed is None:
        keep = np.sort(rng.choice(n_win, size=EVAL_ITERS, replace=False))
    else:
        ex = np.random.default_rng(args.exclude_eval_seed).choice(
            n_win, size=EVAL_ITERS, replace=False)
        pool = np.setdiff1d(np.arange(n_win), ex)
        keep = np.sort(rng.choice(pool, size=EVAL_ITERS, replace=False))
    eval_idx = np.ascontiguousarray(all_idx[keep])
    log(f"val tokens={len(val)}  eval windows={eval_idx.shape[0]}  "
        f"eval tokens={eval_idx.size}  eval_seed={args.eval_seed}")

    budgets = args.budgets if args.budgets else sorted({20, 80, 320, 1000, 2000})
    shapes = args.shapes

    rows = []
    for run, s, budget, seed, ckpt, mult in iter_runs(shapes, budgets, args.seeds, args.lr_mult):
        ck = torch.load(ckpt, map_location="cuda", weights_only=False)
        # A preempted run can leave a ckpt at an earlier step; never treat it
        # as the final model.
        summary_path = os.path.join(os.path.dirname(ckpt), "summary.json")
        if not os.path.exists(summary_path):
            log(f"SKIP {run}: no summary.json (run not finished)")
            continue
        expected = json.load(open(summary_path))["steps"]
        if ck.get("step") != expected:
            log(f"SKIP {run}: ckpt step {ck.get('step')} != summary steps {expected}")
            continue
        out_dir = os.path.join(args.out_dir, run)
        if all(os.path.exists(os.path.join(
                out_dir, f"quant_b{b}_e{b}_g{GROUP}_{args.layout}.json")) for b in BITS):
            log(f"SKIP {run}: already evaluated ({args.layout})")
            continue
        cfg = ModelConfig(**ck["config"])
        model = TinyLM(cfg).to("cuda")
        model.load_state_dict(ck["model"])
        model.eval()
        pristine = {k: v.detach().clone() for k, v in model.state_dict().items()}
        params = sum(x.numel() for x in model.parameters())

        win_fp = evaluate_windows(model, val, eval_idx, "cuda")
        loss_fp = float(win_fp.mean())
        log(f"{run}  fp16={loss_fp:.6f}  ({params/1e6:.2f}M)")

        os.makedirs(out_dir, exist_ok=True)
        for b in BITS:
            t0 = time.time()
            model.load_state_dict(pristine)
            quantize_model(model, b, b, GROUP, args.layout)
            win = evaluate_windows(model, val, eval_idx, "cuda")
            loss = float(win.mean())
            size_mb, _ = model_size_mb(model, b, b)
            row = {
                "tier": s["tier"], "shape": s["name"], "seed": seed, "budget": budget,
                "config": cfg.to_dict(), "params": params,
                "n_layers": cfg.n_layers, "d_model": cfg.d_model,
                "ffn_dim": cfg.ffn_dim,
                "d_over_L": cfg.d_model / cfg.n_layers,
                "mlp_ratio": cfg.ffn_dim / cfg.d_model,
                "body_bits": b, "embed_bits": b, "group_size": GROUP,
                "layout": args.layout, "lr_mult": mult,
                "val_loss": loss, "val_ppl": math.exp(loss),
                "delta_loss": loss - loss_fp,
                "size_mb": size_mb,
                "eval_mode": "subset", "eval_iters": EVAL_ITERS,
                "eval_seed": args.eval_seed, "fp16_val_loss": loss_fp,
                "window_losses": [round(float(x), 6) for x in win],
            }
            with open(os.path.join(out_dir, f"quant_b{b}_e{b}_g{GROUP}_{args.layout}.json"),
                      "w", encoding="utf-8") as f:
                json.dump(row, f, ensure_ascii=False, indent=2)
            rows.append(row)
            log(f"  b{b}/e{b}  loss={loss:.6f}  delta={loss-loss_fp:+.6f}  "
                f"size={size_mb:.2f}MB  ({time.time()-t0:.1f}s)")

        del pristine, model, ck
        torch.cuda.empty_cache()

    summary_path = os.path.join(args.out_dir, "eval_summary.json")
    merged = {}
    def key(r):
        return (r["tier"], r["shape"], r["seed"], r["budget"],
                r["body_bits"], r.get("layout", "flat"), r.get("lr_mult", 1.0))
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            for r in json.load(f):
                merged[key(r)] = r
    for r in rows:
        merged[key(r)] = r
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(list(merged.values()), f, ensure_ascii=False, indent=2)
    log(f"done: {len(rows)} rows this pass, {len(merged)} total -> {summary_path}")


if __name__ == "__main__":
    main()
