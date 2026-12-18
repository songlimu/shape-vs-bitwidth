"""配方稳健性检查：β2=0.999 对照默认 β2=0.95。

跑 e1_d32 × 2000 档，对比默认结果，确认 β2 对 loss 影响小（排序大概率不翻转，
因为 LR 扫描已证明排序对超参稳健）。warmup 对照留待需要时再跑。
"""
import json
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_fineweb")
PY = sys.executable

SHAPE = "e1_d32"
BUDGET = 2000
LR = 1.2e-3  # e1_d32 d=128 的 2x LR


def final_val(run):
    p = os.path.join(BASE, "runs_en", run, "metrics.jsonl")
    last = None
    with open(p, encoding="utf-8") as f:
        for line in f:
            if "val_loss" in line:
                last = line
    return json.loads(last)["val_loss"]


def main():
    cfg = os.path.join(BASE, "runs_en", f"{SHAPE}_b{BUDGET}_s1234", "model_config.json")
    out = os.path.join(BASE, "runs_en", f"{SHAPE}_b{BUDGET}_beta2_s1234")
    if not os.path.exists(os.path.join(out, "summary.json")):
        tokens = int(1_000_000 * BUDGET)
        steps = max(200, tokens // (16 * 512))
        cmd = [PY, "train.py", "--data-dir", DATA, "--out", out, "--config", cfg,
               "--tokens", str(tokens), "--batch", "16", "--seq", "512",
               "--grad-accum", "1", "--lr", f"{LR:.6e}", "--lr-scale", "none",
               "--eval-every", str(max(200, steps // 40)), "--log-every", "50",
               "--seed", "1234", "--beta2", "0.999"]
        ckpt = os.path.join(out, "ckpt.pt")
        if os.path.exists(ckpt):
            cmd += ["--resume", ckpt]
        print("RUN e1_d32_b2000_beta2", flush=True)
        subprocess.run(cmd, cwd=SRC, check=True)

    dflt = final_val(f"{SHAPE}_b{BUDGET}_s1234")
    b2 = final_val(f"{SHAPE}_b{BUDGET}_beta2_s1234")
    print(f"\n=== 配方对照（e1_d32 b2000）===", flush=True)
    print(f"默认 β2=0.95 = {dflt:.4f}", flush=True)
    print(f"β2=0.999    = {b2:.4f}  差={b2-dflt:+.4f}", flush=True)
    print("判据：差 <0.01 → β2 影响小，配方稳健", flush=True)


if __name__ == "__main__":
    main()
