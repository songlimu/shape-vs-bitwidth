"""P0-5 判决性检验：量化分组布局是否与模型宽度耦合。

对 1M 的 5 个形状（b2000, seed 1234）分别用两种布局做 4 位 RTN，
比较逐形状的 4 位掉点。旧实现（flat）在 d=128 时恰好行对齐，
若「d=128 掉点最小」在 row 布局下消失，说明形状×位宽交互是布局伪影。

用法：python3 p05_layout.py [--eval-iters 2000]
"""
import argparse
import json
import os
import subprocess
import sys

from en_shapes import SHAPES

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
RUNS = os.path.join(BASE, "runs_en")
DATA = os.path.join(BASE, "data_fineweb")
OUT = os.path.join(BASE, "results_p05")

p = argparse.ArgumentParser()
p.add_argument("--eval-iters", type=int, default=2000)
p.add_argument("--bits", type=int, default=4)
args = p.parse_args()

shapes = [s["name"] for s in SHAPES if s["tier"] == 1_000_000]
res = {}
for layout in ("flat", "row"):
    for shape in shapes:
        ckpt = os.path.join(RUNS, f"{shape}_b2000_s1234", "ckpt.pt")
        out = os.path.join(OUT, layout, shape)
        cmd = [sys.executable, "quantize.py", "--ckpt", ckpt,
               "--data-dir", DATA, "--out", out,
               "--body-bits", str(args.bits), "--embed-bits", str(args.bits),
               "--group-size", "128", "--layout", layout,
               "--eval-mode", "subset", "--eval-iters", str(args.eval_iters)]
        subprocess.run(cmd, cwd=SRC, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        path = os.path.join(out, f"quant_b{args.bits}_e{args.bits}_g128.json")
        j = json.load(open(path, encoding="utf-8"))
        res[(layout, shape)] = j["delta_loss"]

print(f"\n4-bit delta by shape and layout ({args.bits} bits)")
print(f"{'shape':8s} {'d':>4s} {'flat':>8s} {'row':>8s}")
for shape in shapes:
    d = [s for s in SHAPES if s["name"] == shape][0]["d_model"]
    print(f"{shape:8s} {d:>4d} {res[('flat', shape)]:>8.4f} {res[('row', shape)]:>8.4f}")

for layout in ("flat", "row"):
    vals = [(res[(layout, s)], s) for s in shapes]
    best = min(vals)
    print(f"{layout}: smallest delta {best[1]} ({best[0]:.4f})")
print("DONE", flush=True)
