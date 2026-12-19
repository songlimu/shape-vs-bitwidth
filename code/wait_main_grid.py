"""等主网格 75 个 run 全部完成，写完成标记并自动启动评测 eval_en.py。

独立进程运行。主网格 run 名 = <shape>_b<budget>_s<seed>（不带 _lr tag）。
"""
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs_en")
SRC = os.path.join(BASE, "code")
PY = sys.executable
OUT = os.path.join(BASE, "logs", "main_grid_done.log")
os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)

SHAPES = ["e1_d11", "e1_d26", "e1_d32", "e1_d53", "e1_d96"]
BUDGETS = [20, 80, 320, 1000, 2000]
SEEDS = [1234, 1235, 1236]


def run_name(s, b, seed):
    return f"{s}_b{b:g}_s{seed}"


def main():
    runs = [run_name(s, b, seed) for s in SHAPES for b in BUDGETS for seed in SEEDS]
    while not all(os.path.exists(os.path.join(RUNS, r, "summary.json")) for r in runs):
        time.sleep(120)

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("主网格 75 run 全部完成，开始评测\n")

    cmd = [PY, "eval_en.py", "--budgets", "20", "80", "320", "1000", "2000",
           "--seeds", "1234", "1235", "1236"]
    with open(os.path.join(BASE, "logs", "eval_main.out.log"), "w", encoding="utf-8") as out:
        subprocess.run(cmd, cwd=SRC, stdout=out, stderr=subprocess.STDOUT)

    with open(OUT, "a", encoding="utf-8") as f:
        f.write("评测完成，结果在 results_en/eval_summary.json\n")


if __name__ == "__main__":
    main()
