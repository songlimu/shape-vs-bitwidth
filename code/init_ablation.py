"""初始化对照：μP 初始化 vs 默认 std=0.02。

跑 e1_d11（d=96，μP scale=1.155）和 e1_d96（d=192，μP scale=0.816）的
20 档 + 2000 档，对比默认 std=0.02 的结果，量化初始化对形状效应的污染。
（e1_d32 d=128 的 μP scale=1.0，和默认一样，所以不用它）
"""
import json
import math
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_fineweb")
PY = sys.executable

# shape -> (d_model, lr, muP_init_scale)
SHAPES = {
    "e1_d11": (96, 1.386e-3, math.sqrt(128.0 / 96)),
    "e1_d96": (192, 9.798e-4, math.sqrt(128.0 / 192)),
}
BUDGETS = [20, 2000]


def final_val(run):
    p = os.path.join(BASE, "runs_en", run, "metrics.jsonl")
    last = None
    with open(p, encoding="utf-8") as f:
        for line in f:
            if "val_loss" in line:
                last = line
    return json.loads(last)["val_loss"]


def main():
    for shape, (d, lr, scale) in SHAPES.items():
        for b in BUDGETS:
            cfg = os.path.join(BASE, "runs_en", f"{shape}_b{b}_s1234", "model_config.json")
            out = os.path.join(BASE, "runs_en", f"{shape}_b{b}_muP_s1234")
            if os.path.exists(os.path.join(out, "summary.json")):
                continue
            tokens = int(1_000_000 * b)
            steps = max(200, tokens // (16 * 512))
            cmd = [PY, "train.py", "--data-dir", DATA, "--out", out, "--config", cfg,
                   "--tokens", str(tokens), "--batch", "16", "--seq", "512",
                   "--grad-accum", "1", "--lr", f"{lr:.6e}", "--lr-scale", "none",
                   "--eval-every", str(max(200, steps // 40)), "--log-every", "50",
                   "--seed", "1234", "--init-scale", f"{scale:.6f}"]
            ckpt = os.path.join(out, "ckpt.pt")
            if os.path.exists(ckpt):
                cmd += ["--resume", ckpt]
            print(f"RUN {shape}_b{b}_muP scale={scale:.4f}", flush=True)
            subprocess.run(cmd, cwd=SRC, check=True)

    print("\n=== 初始化对照结果（μP vs 默认 std=0.02）===", flush=True)
    for shape in SHAPES:
        for b in BUDGETS:
            dflt = final_val(f"{shape}_b{b}_s1234")
            mup = final_val(f"{shape}_b{b}_muP_s1234")
            print(f"{shape}_b{b}: 默认(std=0.02)={dflt:.4f}  μP={mup:.4f}  差={mup-dflt:+.4f}",
                  flush=True)


if __name__ == "__main__":
    main()
