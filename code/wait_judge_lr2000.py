"""等 9 个 2000 档 LR run 跑完，自动提取最终 val_loss 并判读 LR 公平性，结果落盘。

独立进程运行（Start-Process 启动），不依赖任何外部唤醒。判读只做「每个形状
三档 LR 的 loss 是否以 1x 规则值为最低」，方向性偏置的最终结论留给人工复核。
"""
import json
import os
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs_en")
OUT = os.path.join(BASE, "logs", "lr2000_judge.md")
os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)

SHAPES = ["e1_d11", "e1_d32", "e1_d96"]
# mult -> run 名里的 tag（en_run.py：mult==1.0 无 tag）
LR_TAGS = [(0.5, "_lr0.5"), (1.0, ""), (2.0, "_lr2")]


def run_name(shape, tag):
    return f"{shape}_b2000{tag}_s1234"


def final_val_loss(run):
    p = os.path.join(RUNS, run, "metrics.jsonl")
    last = None
    with open(p, encoding="utf-8") as f:
        for line in f:
            if "val_loss" in line:
                last = line
    return json.loads(last)["val_loss"]


def main():
    runs = [run_name(s, tag) for s in SHAPES for _, tag in LR_TAGS]
    while not all(os.path.exists(os.path.join(RUNS, r, "summary.json")) for r in runs):
        time.sleep(60)

    lines = ["# 2000 档 LR 公平性判读（自动生成）", ""]
    for s in SHAPES:
        vals = {}
        for mult, tag in LR_TAGS:
            vals[mult] = final_val_loss(run_name(s, tag))
        best = min(vals, key=vals.get)
        parts = [f"{m}x={v:.4f}" for m, v in sorted(vals.items())]
        lines.append(f"**{s}**: " + "  ".join(parts) + f"  → 最优 {best}x")
    lines.append("")
    lines.append("判读规则：三个形状的最优 LR 都 ≈1x（规则值）→ 公平；"
                 "深窄偏 2x、宽浅偏 0.5x（方向相反）→ 方向性偏置，需改 LR 补深度缩放。")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("judge done ->", OUT, flush=True)


if __name__ == "__main__":
    main()
