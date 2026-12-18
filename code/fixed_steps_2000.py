"""Fixed 2000-step arm: train all five 10M shapes x 3 seeds for 2000 steps
(16.384M tokens, 1.64 bytes/param) with the grid recipe (lr-mult 0.125,
cuda graph) and evaluate them at 8/4/3/2 bits, row layout, 2000 windows.

Runs go to runs_fixed2000/<shape>_s<seed>; quant json to
results_fixed2000/<shape>_s<seed>/quant_b{b}_e{b}_g128_row.json.

Usage: python3 fixed_steps_2000.py [--shapes ...] [--seeds ...] [--gpu 0]
"""
import argparse
import json
import os
import subprocess
import sys

from en_shapes import SHAPES, to_model_config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_20b")
RUNS = os.path.join(BASE, "runs_fixed2000")
OUT = os.path.join(BASE, "results_fixed2000")
PY = sys.executable
STEPS = 2000
TOKENS = STEPS * 16 * 512
LR_MULT = 0.125
BITS = [8, 4, 3, 2]

p = argparse.ArgumentParser()
p.add_argument("--shapes", nargs="*", default=["e10_d09", "e10_d15", "e10_d21", "e10_d32", "e10_d59"])
p.add_argument("--seeds", nargs="*", type=int, default=[1234, 1235, 1236])
args = p.parse_args()

for name in args.shapes:
    shape = [s for s in SHAPES if s["name"] == name][0]
    cfg = to_model_config(shape)
    lr = 6e-4 * (512.0 / cfg.d_model) ** 0.5 * LR_MULT
    for sd in args.seeds:
        out = os.path.join(RUNS, f"{name}_s{sd}")
        if os.path.exists(os.path.join(out, "summary.json")):
            print("skip train", out, flush=True)
        else:
            os.makedirs(out, exist_ok=True)
            cfg_path = os.path.join(out, "model_config.json")
            json.dump(cfg.to_dict(), open(cfg_path, "w"))
            cmd = [PY, "train.py", "--data-dir", DATA, "--out", out,
                   "--config", cfg_path, "--tokens", str(TOKENS),
                   "--batch", "16", "--seq", "512", "--grad-accum", "1",
                   "--lr", f"{lr:.6e}", "--lr-scale", "none",
                   "--eval-every", "200", "--log-every", "50",
                   "--seed", str(sd), "--cuda-graph"]
            print("RUN", name, sd, flush=True)
            subprocess.run(cmd, cwd=SRC, check=True)
        qout = os.path.join(OUT, f"{name}_s{sd}")
        for b in BITS:
            os.makedirs(qout, exist_ok=True)
            qjson = os.path.join(qout, f"quant_b{b}_e{b}_g128.json")
            if os.path.exists(qjson):
                continue
            qcmd = [PY, "quantize.py", "--ckpt", os.path.join(out, "ckpt.pt"),
                    "--data-dir", DATA, "--out", qout,
                    "--body-bits", str(b), "--embed-bits", str(b),
                    "--group-size", "128", "--layout", "row",
                    "--eval-mode", "subset", "--eval-iters", "2000"]
            subprocess.run(qcmd, cwd=SRC, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        j = json.load(open(os.path.join(qout, "quant_b8_e8_g128.json")))
        print(f"{name} s{sd} 8-bit val_loss={j['val_loss']:.6f}", flush=True)
print("done", flush=True)
