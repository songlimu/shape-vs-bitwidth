"""对比旧口径（40 个随机窗口、无固定种子）和固定全量验证集口径的结果。"""
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(BASE, "results")
NEW = os.path.join(BASE, "results_fixed")
SHAPES = ["shape16", "shape32", "shape64"]
CONFIGS = [(16, 16), (16, 8), (8, 8), (4, 8), (4, 16), (3, 8), (2, 8)]
NAMES = {(16, 16): "纯 FP16", (16, 8): "body16+embed8", (8, 8): "8 位",
         (4, 8): "4 位", (4, 16): "4 位+embed16", (3, 8): "3 位", (2, 8): "2 位"}


def load(d, shape, b, e):
    p = os.path.join(d, shape, f"quant_b{b}_e{e}_g128.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    lines = ["# 新旧评估口径对比", ""]
    lines.append("旧口径：每次随机抽 40 个窗口（约 32.8 万 token），进程不固定种子。")
    lines.append("新口径：整份验证集，162 个窗口，132.7 万 token，顺序切分、互不重叠。")
    lines.append("")

    lines.append("## 各配置（新口径，Δ 相对纯 FP16）")
    lines.append("")
    lines.append("| 形状 | 配置 | 损失 | Δ损失 | 困惑度 | 体积 MB |")
    lines.append("|---|---|---|---|---|---|")
    for shape in SHAPES:
        for b, e in CONFIGS:
            r = load(NEW, shape, b, e)
            if r is None:
                continue
            lines.append(
                f"| {shape} | {NAMES[(b, e)]} | {r['val_loss']:.4f} | "
                f"{r['delta_loss']:+.4f} | {r['val_ppl']:.2f} | {r['size_mb']:.1f} |"
            )
    lines.append("")

    lines.append("## 同一配置新旧口径之差（新减旧）")
    lines.append("")
    lines.append("| 形状 | 配置 | 旧 | 新 | 差 |")
    lines.append("|---|---|---|---|---|")
    diffs = []
    for shape in SHAPES:
        for b, e in CONFIGS:
            o = load(OLD, shape, b, e)
            n = load(NEW, shape, b, e)
            if o is None or n is None:
                continue
            d = n["val_loss"] - o["val_loss"]
            diffs.append(abs(d))
            lines.append(
                f"| {shape} | {NAMES[(b, e)]} | {o['val_loss']:.4f} | "
                f"{n['val_loss']:.4f} | {d:+.4f} |"
            )
    lines.append("")
    if diffs:
        lines.append(
            f"同一配置换样本后损失平均偏移 {sum(diffs)/len(diffs):.4f}，"
            f"最大 {max(diffs):.4f}。这就是旧口径的抽样噪声量级。"
        )
        lines.append("")

    lines.append("## 形状排序（新口径）")
    lines.append("")
    for b, e in CONFIGS:
        items = []
        for shape in SHAPES:
            r = load(NEW, shape, b, e)
            if r is not None:
                items.append((r["val_loss"], shape))
        items.sort()
        order = " < ".join(f"{s} {v:.4f}" for v, s in items)
        lines.append(f"- {NAMES[(b, e)]}：{order}")
    lines.append("")

    path = os.path.join(NEW, "compare.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
