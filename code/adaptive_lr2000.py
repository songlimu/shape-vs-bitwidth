"""e1_d11 探测完成后，自适应决定 e1_d32/e1_d96 跑 3x 还是 8x。

独立进程运行。等 e1_d11 的 3x/4x 都完成，读 2x/3x/4x 判断顶点方向，
然后自动启动 e1_d32/e1_d96 的 3x 或 8x 扫描。结果写 lr2000_adaptive.log。
"""
import json
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs_en")
SRC = os.path.join(BASE, "code")
PY = sys.executable
OUT = os.path.join(BASE, "logs", "lr2000_adaptive.log")
os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)


def final_val(run):
    p = os.path.join(RUNS, run, "metrics.jsonl")
    last = None
    with open(p, encoding="utf-8") as f:
        for line in f:
            if "val_loss" in line:
                last = line
    return json.loads(last)["val_loss"]


def log(msg):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def main():
    m3 = os.path.join(RUNS, "e1_d11_b2000_lr3_s1234", "summary.json")
    m4 = os.path.join(RUNS, "e1_d11_b2000_lr4_s1234", "summary.json")
    while not (os.path.exists(m3) and os.path.exists(m4)):
        time.sleep(30)

    v2 = final_val("e1_d11_b2000_lr2_s1234")
    v3 = final_val("e1_d11_b2000_lr3_s1234")
    v4 = final_val("e1_d11_b2000_lr4_s1234")
    log(f"e1_d11 探测: 2x={v2:.4f} 3x={v3:.4f} 4x={v4:.4f}")

    if v4 < v2 - 0.003:
        nxt = "8"
        log(f"4x({v4:.4f}) 明显 < 2x({v2:.4f})，顶点在右 → 跑 8x")
    else:
        nxt = "3"
        log(f"4x({v4:.4f}) 不低于 2x({v2:.4f})，顶点在 2x~4x → 跑 3x")

    cmd = [PY, "en_run.py", "--shapes", "e1_d32", "e1_d96", "--budgets", "2000",
           "--seeds", "1234", "--lr-mult", nxt, "--data", "data_fineweb"]
    log("启动: " + " ".join(cmd))
    subprocess.run(cmd, cwd=SRC)
    log("自适应扫描完成")


if __name__ == "__main__":
    main()
