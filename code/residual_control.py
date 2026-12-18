"""residual_scaled 对照：分支缩放 1/sqrt(2L) 开 vs 关。

对指定形状/预算训练 residual_scaled=False 的模型（其余配方不变），
用 2000 窗口复评 8 位 loss，并与网格（residual_scaled=True）的同配置比较。

1M 用 e1_d32（L=4，已跑）；3M 建议 e3_d09（L=15）和 e3_d96（L=3），检验
惩罚是否随深度放大。

用法：
    python3 residual_control.py --shapes e1_d32 --budgets 20 2000 --cuda-graph
    python3 residual_control.py --shapes e3_d09 e3_d96 --budgets 2000 \
        --lr-mult 0.5 --layout row --cuda-graph
"""
import argparse
import json
import os
import subprocess
import sys

from en_shapes import SHAPES, to_model_config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_fineweb")
RUNS = os.path.join(BASE, "runs_en")
OUT = os.path.join(BASE, "results_residual")

GRID_LR = {1_000_000: 1.0, 3_000_000: 0.5, 10_000_000: 1.0}

p = argparse.ArgumentParser()
p.add_argument("--shapes", nargs="*", default=["e1_d32"])
p.add_argument("--budgets", nargs="*", type=float, default=[20, 2000])
p.add_argument("--lr-mult", type=float, default=None)
p.add_argument("--layout", choices=["flat", "row"], default="row")
p.add_argument("--cuda-graph", action="store_true")
args = p.parse_args()

for name in args.shapes:
    shape = [s for s in SHAPES if s["name"] == name][0]
    cfg = to_model_config(shape)
    cfg.residual_scaled = False
    mult = args.lr_mult if args.lr_mult is not None else GRID_LR.get(shape["tier"], 1.0)
    lr = 6e-4 * (512.0 / cfg.d_model) ** 0.5 * mult

    for b in args.budgets:
        tokens = int(shape["tier"] * b)
        out = os.path.join(RUNS, f"{name}_b{b:g}_rsFalse_s1234")
        if os.path.exists(os.path.join(out, "summary.json")):
            print(f"skip {out}", flush=True)
        else:
            os.makedirs(out, exist_ok=True)
            cfg_path = os.path.join(out, "model_config.json")
            json.dump(cfg.to_dict(), open(cfg_path, "w"))
            steps = max(200, tokens // (16 * 512))
            cmd = [sys.executable, "train.py", "--data-dir", DATA, "--out", out,
                   "--config", cfg_path, "--tokens", str(tokens), "--batch", "16",
                   "--seq", "512", "--grad-accum", "1", "--lr", f"{lr:.6e}",
                   "--lr-scale", "none", "--eval-every", str(max(200, steps // 40)),
                   "--log-every", "50", "--seed", "1234"]
            if args.cuda_graph:
                cmd.append("--cuda-graph")
            ckpt_path = os.path.join(out, "ckpt.pt")
            if os.path.exists(ckpt_path):
                cmd += ["--resume", ckpt_path]
            print("RUN", out, flush=True)
            subprocess.run(cmd, cwd=SRC, check=True)

        qout = os.path.join(OUT, f"{name}_b{b:g}_rsFalse_s1234")
        qcmd = [sys.executable, "quantize.py", "--ckpt",
                os.path.join(out, "ckpt.pt"), "--data-dir", DATA, "--out", qout,
                "--body-bits", "8", "--embed-bits", "8", "--group-size", "128",
                "--layout", args.layout, "--eval-mode", "subset", "--eval-iters", "2000"]
        subprocess.run(qcmd, cwd=SRC, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        j = json.load(open(os.path.join(qout, "quant_b8_e8_g128.json"), encoding="utf-8"))
        print(f"{name} b{b:g} residual_scaled=False  8-bit val_loss={j['val_loss']:.6f}",
              flush=True)

# baseline from the grid evaluation (same layout and lr tag)
summary = os.path.join(BASE, "results_en", "eval_summary.json")
if os.path.exists(summary):
    rows = json.load(open(summary, encoding="utf-8"))
    for name in args.shapes:
        shape = [s for s in SHAPES if s["name"] == name][0]
        mult = args.lr_mult if args.lr_mult is not None else GRID_LR.get(shape["tier"], 1.0)
        for b in args.budgets:
            base = [r["val_loss"] for r in rows if r["shape"] == name
                    and r["seed"] == 1234 and r["budget"] == b and r["body_bits"] == 8
                    and r.get("layout", "flat") == args.layout
                    and abs(r.get("lr_mult", 1.0) - mult) < 1e-9]
            if base:
                print(f"{name} b{b:g} residual_scaled=True (grid baseline) "
                      f"8-bit {base[0]:.6f}", flush=True)
print("done", flush=True)
