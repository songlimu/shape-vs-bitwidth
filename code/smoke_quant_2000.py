"""2000 档量化冒烟：验证 3 位在充分训练下是否临界不塌（R 定义的前提）。

用已复用的 3 个 2000 档 2x checkpoint（e1_d11/e1_d32/e1_d96），各量化 8/4/3/2 位，
看 delta_loss。之前只在 20 档验证过 3 位临界，2000 档 loss 更低、量化表现可能不同。
"""
import json
import math
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_fineweb")
RUNS = ["e1_d11_b2000_s1234", "e1_d32_b2000_s1234", "e1_d96_b2000_s1234"]
OUT_ROOT = os.path.join(BASE, "smoke_2000")
BITS = (8, 4, 3, 2)


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    for run in RUNS:
        ckpt = os.path.join(BASE, "runs_en", run, "ckpt.pt")
        out = os.path.join(OUT_ROOT, run)
        os.makedirs(out, exist_ok=True)
        rows = {}
        for b in BITS:
            subprocess.run(
                [sys.executable, "quantize.py", "--ckpt", ckpt, "--data-dir", DATA,
                 "--out", out, "--body-bits", str(b), "--embed-bits", str(b),
                 "--eval-mode", "subset", "--eval-iters", "2000"],
                cwd=SRC, check=True)
            with open(os.path.join(out, f"quant_b{b}_e{b}_g128.json"), encoding="utf-8") as f:
                rows[b] = json.load(f)
        fp = rows[8]["fp16_val_loss"]
        print(f"{run}: fp16={fp:.4f} | "
              f"8bit d={rows[8]['delta_loss']:+.4f} 4bit d={rows[4]['delta_loss']:+.4f} "
              f"3bit d={rows[3]['delta_loss']:+.4f} 2bit d={rows[2]['delta_loss']:+.4f}",
              flush=True)

    print("\n=== 判读（3 位是否临界不塌）===")
    for run in RUNS:
        out = os.path.join(OUT_ROOT, run)
        with open(os.path.join(out, "quant_b3_e3_g128.json"), encoding="utf-8") as f:
            d3 = json.load(f)["delta_loss"]
        with open(os.path.join(out, "quant_b2_e2_g128.json"), encoding="utf-8") as f:
            d2 = json.load(f)["delta_loss"]
        status = "临界不塌 ✓" if d3 < 1.0 else ("偏大 ⚠" if d3 < 2.0 else "塌了 ✗")
        print(f"{run}: 3位 delta={d3:+.4f} ({status})  2位 delta={d2:+.4f} (应崩)", flush=True)


if __name__ == "__main__":
    main()
