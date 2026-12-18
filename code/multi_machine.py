"""2 卡调度：10M 的 20 run 分 2 组（按 seed），每卡跑一个 seed 的全部（5 形状 × 2 预算 = 10 run）。

租机 2×3090（1 台 2 卡）。每卡用 CUDA_VISIBLE_DEVICES 指定，串行跑 10 run。
10M@2000 是成本大头（每 run ~79h @3090），2 卡并行墙钟 ~16.5 天。
"""
SHAPES_10M = ["e10_d09", "e10_d15", "e10_d21", "e10_d32", "e10_d59"]


def main():
    print("=== 10M 训练（2 卡，按 seed 分 2 组）===")
    for gpu, seed in [(0, 1234), (1, 1235)]:
        print(f"\n[GPU{gpu}] seed={seed}（5 形状 × 20/2000 = 10 run）")
        print(f"  CUDA_VISIBLE_DEVICES={gpu} python en_run.py --tiers 10 --budgets 20 2000 "
              f"--seeds {seed} --shapes {' '.join(SHAPES_10M)} --data data_fineweb")

    print("\n=== 规模轴 LR 标定（租机后先跑，单 GPU，2000 档充分）===")
    print("CUDA_VISIBLE_DEVICES=0 python en_run.py --shapes e10_d32 "
          "--budgets 2000 --seeds 1234 --lr-mult 0.5 1 --data data_fineweb")

    print("\n=== 评测（训练完后）===")
    print("python eval_en.py --shapes " + " ".join(SHAPES_10M) +
          " --budgets 20 2000 --seeds 1234 1235")


if __name__ == "__main__":
    main()
