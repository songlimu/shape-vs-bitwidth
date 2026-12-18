"""Subword (BPE) contrast: train one 1M shape on the subword corpus for
2B tokens (1M tier x 2000 budget, lr-mult 1.0 = the 1M grid recipe, 1 seed)
and evaluate it at 8/4/3/2 bits with row layout on 2000 subword-val windows.

Usage (CUDA_VISIBLE_DEVICES picks the GPU):
    python3 subword_run.py --shape e1_d11
Outputs:
    runs_subword/<shape>_sub_s1234/
    results_subword/<shape>_sub_s1234/quant_b{b}_e{b}_g128_row.json
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

from config import ModelConfig
from en_shapes import SHAPES, to_model_config
from model import TinyLM
from quantize import (
    build_eval_index, evaluate_windows, load_val, model_size_mb, quantize_model,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_subword")
RUNS = os.path.join(BASE, "runs_subword")
OUT = os.path.join(BASE, "results_subword")
PY = sys.executable
TOKENS = 2_000_000_000
SEED = 1234
LR_MULT = 1.0
BITS = [8, 4, 3, 2]
EVAL_ITERS, EVAL_SEED, BATCH, SEQ, GROUP = 2000, 20261127, 16, 512, 128

p = argparse.ArgumentParser()
p.add_argument("--shape", default="e1_d11")
p.add_argument("--seed", type=int, default=1234)
args = p.parse_args()
name = args.shape
SEED = args.seed
shape = [s for s in SHAPES if s["name"] == name][0]

meta = json.load(open(os.path.join(DATA, "tokens", "meta.json")))
V = int(meta["vocab_size"])

cfg = to_model_config(shape)
cfg.vocab_size = V
lr = 6e-4 * (512.0 / cfg.d_model) ** 0.5 * LR_MULT

out = os.path.join(RUNS, f"{name}_sub_s{SEED}")
steps = TOKENS // (BATCH * SEQ)
if os.path.exists(os.path.join(out, "summary.json")):
    print("skip train", out, flush=True)
else:
    os.makedirs(out, exist_ok=True)
    cfg_path = os.path.join(out, "model_config.json")
    json.dump(cfg.to_dict(), open(cfg_path, "w"))
    cmd = [PY, "train.py", "--data-dir", DATA, "--out", out, "--config", cfg_path,
           "--tokens", str(TOKENS), "--batch", str(BATCH), "--seq", str(SEQ),
           "--grad-accum", "1", "--lr", f"{lr:.6e}", "--lr-scale", "none",
           "--eval-every", str(max(200, steps // 40)), "--log-every", "50",
           "--seed", str(SEED), "--cuda-graph"]
    print("RUN", name, f"vocab={V} tokens={TOKENS} steps={steps} lr={lr:.3e}", flush=True)
    subprocess.run(cmd, cwd=SRC, check=True)

# evaluate
val = load_val(DATA)
eval_idx = build_eval_index(len(val), BATCH, SEQ, mode="subset",
                            iters=EVAL_ITERS, seed=EVAL_SEED)
qout = os.path.join(OUT, f"{name}_sub_s{SEED}")
os.makedirs(qout, exist_ok=True)
ck = torch.load(os.path.join(out, "ckpt.pt"), map_location="cuda", weights_only=False)
mcfg = ModelConfig(**ck["config"])
model = TinyLM(mcfg).to("cuda")
model.load_state_dict(ck["model"])
model.eval()
pristine = {k: v.detach().clone() for k, v in model.state_dict().items()}
params = sum(x.numel() for x in model.parameters())
win_fp = evaluate_windows(model, val, eval_idx, "cuda")
loss_fp = float(win_fp.mean())
print(f"{name} subword fp16={loss_fp:.6f} params={params/1e6:.3f}M", flush=True)
for b in BITS:
    t0 = time.time()
    model.load_state_dict(pristine)
    quantize_model(model, b, b, GROUP, "row")
    win = evaluate_windows(model, val, eval_idx, "cuda")
    loss = float(win.mean())
    size_mb, _ = model_size_mb(model, b, b)
    row = {
        "tier": shape["tier"], "shape": name, "seed": SEED, "budget": 2000.0,
        "tokenizer": "byte-level BPE", "vocab_size": V,
        "config": mcfg.to_dict(), "params": params,
        "n_layers": mcfg.n_layers, "d_model": mcfg.d_model, "ffn_dim": mcfg.ffn_dim,
        "body_bits": b, "embed_bits": b, "group_size": GROUP, "layout": "row",
        "lr_mult": LR_MULT, "val_loss": loss, "val_ppl": math.exp(loss),
        "delta_loss": loss - loss_fp, "size_mb": size_mb,
        "eval_mode": "subset", "eval_iters": EVAL_ITERS, "eval_seed": EVAL_SEED,
        "fp16_val_loss": loss_fp,
        "window_losses": [round(float(x), 6) for x in win],
    }
    json.dump(row, open(os.path.join(qout, f"quant_b{b}_e{b}_g{GROUP}_row.json"), "w"),
              ensure_ascii=False, indent=2)
    print(f"  {name} subword b{b}/e{b} loss={loss:.6f} delta={loss-loss_fp:+.6f} "
          f"size={size_mb:.2f}MB ({time.time()-t0:.1f}s)", flush=True)
print(f"SUBWORD_RUN_DONE {name}", flush=True)
