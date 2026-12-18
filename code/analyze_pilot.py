"""Summarize pilot results and write a markdown table plus Go/No-Go notes."""
import csv
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results")
SHAPES = ["shape16", "shape32", "shape64"]


def load_rows():
    rows = []
    for shape in SHAPES:
        d = os.path.join(RESULTS, shape)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.startswith("quant_") and fn.endswith(".json"):
                with open(os.path.join(d, fn), "r", encoding="utf-8") as f:
                    item = json.load(f)
                item["shape"] = shape
                item["file"] = fn
                rows.append(item)
    return rows


def pick(rows, shape, body_bits, embed_bits):
    for r in rows:
        if (
            r["shape"] == shape
            and r.get("body_bits") == body_bits
            and r.get("embed_bits") == embed_bits
        ):
            return r
    return None


def main():
    rows = load_rows()
    if not rows:
        print("no results yet")
        return

    lines = ["# 试点结果", ""]
    lines.append("| 形状 | body 位 | embed 位 | 验证损失 | 困惑度 | 体积 MB | Δ损失 |")
    lines.append("|---|---|---|---|---|---|---|")

    baselines = {}
    for shape in SHAPES:
        base = pick(rows, shape, 16, 16)
        if base is None:
            base = pick(rows, shape, 16, 8)
        if base is not None:
            baselines[shape] = base

    table_rows = []
    for shape in SHAPES:
        base = baselines.get(shape)
        for r in sorted(
            [x for x in rows if x["shape"] == shape],
            key=lambda x: (x.get("body_bits", 99), x.get("embed_bits", 99)),
        ):
            delta = ""
            if base is not None:
                delta = f"{r['val_loss'] - base['val_loss']:+.4f}"
            lines.append(
                f"| {shape} | {r.get('body_bits')} | {r.get('embed_bits')} | "
                f"{r['val_loss']:.4f} | {r['val_ppl']:.3f} | {r['size_mb']:.1f} | {delta} |"
            )
            table_rows.append(
                {
                    "shape": shape,
                    "body_bits": r.get("body_bits"),
                    "embed_bits": r.get("embed_bits"),
                    "val_loss": r["val_loss"],
                    "val_ppl": r["val_ppl"],
                    "size_mb": r["size_mb"],
                    "delta_loss": (
                        r["val_loss"] - base["val_loss"] if base is not None else ""
                    ),
                }
            )

    lines.append("")
    lines.append("## Go / No-Go")
    lines.append("")
    base_losses = {s: baselines[s]["val_loss"] for s in baselines}
    if base_losses:
        spread = max(base_losses.values()) - min(base_losses.values())
        lines.append(f"- FP16 基准的形状差异（最大减最小）：{spread:.4f}")
    for shape in SHAPES:
        base = baselines.get(shape)
        q4 = pick(rows, shape, 4, 8) or pick(rows, shape, 4, 16)
        if base is not None and q4 is not None:
            lines.append(
                f"- {shape} 4 位相对基准的损失变化：{q4['val_loss'] - base['val_loss']:+.4f}"
            )
    lines.append("- 只有 1 个种子，形状效应和噪声还分不开；主实验要补种子。")

    os.makedirs(RESULTS, exist_ok=True)
    md_path = os.path.join(RESULTS, "pilot_analysis.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    csv_path = os.path.join(RESULTS, "pilot_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)
    print("\n".join(lines))
    print(f"saved {md_path} and {csv_path}")


if __name__ == "__main__":
    main()
