"""Smoke test: does 3-bit survive on FineWeb-Edu? (gate for the R definition)

Trains e1_d32 @20 b/p (one seed) if needed, then quantizes to 8/4/3/2 bits
(uniform body + embedding) and reports FP16 vs each width on a fixed subset of
the validation set. This decides whether the 8->3 bit endpoint behind R still
means "critical cost" or has collapsed into "breakage".
"""
import json
import math
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_fineweb")
RUN = "e1_d32_b20_s1234"
EVAL_ITERS = 2000  # 2000 windows x 16 x 512 = 16.4M tokens, enough and fast


def main():
    ckpt = os.path.join(BASE, "runs_en", RUN, "ckpt.pt")
    if not os.path.exists(ckpt):
        print("[train] e1_d32 @20 b/p", flush=True)
        subprocess.run(
            [sys.executable, "en_run.py", "--tiers", "1", "--shapes", "e1_d32",
             "--budgets", "20", "--seeds", "1234", "--data", DATA],
            cwd=SRC, check=True)

    out = os.path.join(BASE, "smoke")
    rows = []
    for b in (8, 4, 3, 2):
        subprocess.run(
            [sys.executable, "quantize.py", "--ckpt", ckpt, "--data-dir", DATA,
             "--out", out, "--body-bits", str(b), "--embed-bits", str(b),
             "--eval-mode", "subset", "--eval-iters", str(EVAL_ITERS)],
            cwd=SRC, check=True)
        with open(os.path.join(out, f"quant_b{b}_e{b}_g128.json"), encoding="utf-8") as f:
            rows.append(json.load(f))

    print("\n=== 量化冒烟（e1_d32 @20 b/p, subset {} 窗口）===".format(EVAL_ITERS))
    fp = rows[0]["fp16_val_loss"]
    print(f"FP16 loss = {fp:.4f}")
    for r in rows:
        b = r["body_bits"]
        d = r["delta_loss"]
        print(f"  {b} 位: loss={r['val_loss']:.4f}  delta={d:+.4f}  "
              f"ppl={math.exp(r['val_loss']):.0f}")

    d8 = rows[0]["delta_loss"]   # 8-bit
    d3 = rows[2]["delta_loss"]   # 3-bit
    d2 = rows[3]["delta_loss"]   # 2-bit
    print("\n判断：")
    print(f"  8 位近无损？ delta={d8:+.4f}（应接近 0）")
    print(f"  3 位临界？   delta={d3:+.4f}（应明显上升但不崩，< ~1 nat）")
    print(f"  2 位崩？     delta={d2:+.4f}（应暴涨）")
    if d3 > 2.0:
        print("  [FAIL] 3 位塌了（delta>2 nat）：R 的 8->3 端点踩空，需改用 8->4")
    elif d3 > 1.0:
        print("  [WARN] 3 位损伤偏大（>1 nat）：检查是否接近崩，考虑 8->4 端点")
    else:
        print("  [OK] 3 位临界不塌：R 定义（8->3）成立，可跑 LR 冒烟 + 全网格")


if __name__ == "__main__":
    main()
