"""自动接续：等配方检查完成后，自动启动本机 3M 训练。

配方检查（recipe_check.py）已在独立进程跑，本脚本等它的结果出现后，
自动启动 3M 训练（en_run.py --tiers 3）。之后 subword 对照由我另行安排。
"""
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
PY = sys.executable


def main():
    # 等配方检查完成（beta2 run 的 summary 出现）
    marker = os.path.join(BASE, "runs_en", "e1_d32_b2000_beta2_s1234", "summary.json")
    while not os.path.exists(marker):
        time.sleep(60)

    # 启动本机 3M 训练（5 形状 × 20/2000 × 3 种子 = 30 run，~4-5 天）
    cmd = [PY, "en_run.py", "--tiers", "3", "--budgets", "20", "2000",
           "--seeds", "1234", "1235", "1236", "--data", "data_fineweb"]
    print("配方检查完成，启动 3M 训练", flush=True)
    subprocess.run(cmd, cwd=SRC)


if __name__ == "__main__":
    main()
