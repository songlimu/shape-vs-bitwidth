"""3M 初始化对照：μP 初始化 vs 默认 std=0.02。

用 e3_d32（d=192，μP scale=sqrt(128/192)=0.816）；d=128 的形状 scale=1.0，
与默认无差别，不能用。基线（默认初始化）取 3M 网格的 e3_d32 两个档。

用法：python3 init_ablation_3m.py [--cuda-graph]
"""
import argparse
import json
import math
import os
import subprocess
import sys

from en_shapes import SHAPES, to_model_config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_fineweb")
RUNS = os.path.join(BASE, "runs_en")
PY = sys.executable

SHAPE = "e3_d32"
BUDGETS = [20, 2000]
LR_MULT = 0.5
SRC_RUN = f"{SHAPE}_b2000_lr0.5_s1234"

p = argparse.ArgumentParser()
p.add_argument("--cuda-graph", action="store_true")
args = p.parse_args()

shape = [s for s in SHAPES if s["name"] == SHAPE][0]
cfg = to_model_config(shape)
d = cfg.d_model
muP_scale = math.sqrt(128.0 / d)
base_lr = 6e-4 * (512.0 / d) ** 0.5
lr = base_lr * LR_MULT

for b in BUDGETS:
    tokens = int(shape["tier"] * b)
    out = os.path.join(RUNS, f"{SHAPE}_b{b:g}_muP_s1234")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"skip {out}", flush=True)
        continue
    os.makedirs(out, exist_ok=True)
    cfg_path = os.path.join(out, "model_config.json")
    json.dump(cfg.to_dict(), open(cfg_path, "w"))
    steps = max(200, tokens // (16 * 512))
    cmd = [PY, "train.py", "--data-dir", DATA, "--out", out, "--config", cfg_path,
           "--tokens", str(tokens), "--batch", "16", "--seq", "512",
           "--grad-accum", "1", "--lr", f"{lr:.6e}", "--lr-scale", "none",
           "--eval-every", str(max(200, steps // 40)), "--log-every", "50",
           "--seed", "1234", "--init-scale", f"{muP_scale:.6f}"]
    if args.cuda_graph:
        cmd.append("--cuda-graph")
    print("RUN", out, f"muP_scale={muP_scale:.3f} lr={lr:.3e}", flush=True)
    subprocess.run(cmd, cwd=SRC, check=True)

print("done", flush=True)
