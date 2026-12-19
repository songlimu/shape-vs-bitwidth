"""等 15 个 2000 档 LR run（5 档 x 3 形状）跑完，输出完整 loss-LR 曲线 + 顶点判断。

独立进程运行。覆盖 0.5x/1x/2x/3x/4x 五档，用于确认 2x 是不是真顶点。
"""
import json
import os
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs_en")
OUT = os.path.join(BASE, "logs", "lr2000_judge_v2.md")
os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)

SHAPES = ["e1_d11", "e1_d32", "e1_d96"]
LR_TAGS = [(0.5, "_lr0.5"), (1.0, ""), (2.0, "_lr2"), (3.0, "_lr3"), (4.0, "_lr4")]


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

    lines = ["# 2000 档 LR 顶点判读（5 档，自动生成）", ""]
    for s in SHAPES:
        vals = {m: final_val_loss(run_name(s, tag)) for m, tag in LR_TAGS}
        best = min(vals, key=vals.get)
        parts = [f"{m}x={v:.4f}" for m, v in sorted(vals.items())]
        lines.append(f"**{s}**: " + "  ".join(parts) + f"  → 顶点 {best}x")
    lines.append("")
    lines.append("判读：三个形状的顶点是否都落在 2x~3x；若 4x 仍最低说明规则 LR 严重偏小。")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("judge v2 done ->", OUT, flush=True)


if __name__ == "__main__":
    main()
