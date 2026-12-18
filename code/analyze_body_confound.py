"""Check whether shape differences in quantisation damage are confounded by the
share of parameters that sit in the tied embedding.

Wide shapes spend more of a fixed parameter budget on the embedding (which we
keep at 8 bit), so fewer of their parameters are hit by the body bit-width.
This script recomputes delta losses normalised by body parameters and prints
the resulting ranking next to the raw one.
"""
import json
import os
import statistics

from main_shapes import SHAPES, shape_params, VOCAB_SIZE

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY = os.path.join(BASE, "results_main", "eval_summary.json")
OUT = os.path.join(BASE, "results_main", "body_confound.md")

BITS = (8, 6, 4, 3, 2)


def body_params(shape):
    n = shape_params(shape)
    emb = VOCAB_SIZE * shape["d_model"]
    return n, emb, n - emb


def main():
    rows = json.load(open(SUMMARY, encoding="utf-8"))
    info = {s["name"]: (s["tier"], *body_params(s)) for s in SHAPES}

    lines = ["# 嵌入占比混杂检查", ""]

    for tier in (30_000_000, 50_000_000, 100_000_000):
        names = [s["name"] for s in SHAPES if s["tier"] == tier]
        have = [n for n in names if any(r["shape"] == n for r in rows)]
        if not have:
            continue
        lines.append(f"## {tier//1_000_000}M")
        lines.append("")
        lines.append("| 形状 | 总参数 | 嵌入占比 | body | FP16 | " + " | ".join(f"b{b} Δ" for b in BITS) + " | b3 Δ/body(M) |")
        lines.append("|---|---|---|---|---|" + "---|" * (len(BITS) + 1))

        ranks_raw, ranks_norm = {}, {}
        for n in have:
            _, total, emb, body = info[n]
            fp = [r["val_loss"] for r in rows
                  if r["shape"] == n and r["body_bits"] == 16 and r["embed_bits"] == 16]
            if not fp:
                continue
            cells = []
            deltas = {}
            for b in BITS:
                v = [r["delta_loss"] for r in rows
                     if r["shape"] == n and r["body_bits"] == b and r["embed_bits"] == 8]
                if v:
                    deltas[b] = statistics.mean(v)
                    cells.append(f"{deltas[b]:+.4f}")
                else:
                    cells.append("n/a")
            b3 = deltas.get(3)
            norm = f"{b3 / (body / 1e6):.4f}" if b3 is not None else "n/a"
            lines.append(
                f"| {n} | {total/1e6:.2f}M | {emb/total*100:.1f}% | {body/1e6:.2f}M | "
                f"{statistics.mean(fp):.4f} | " + " | ".join(cells) + f" | {norm} |"
            )
            if b3 is not None:
                ranks_raw[n] = b3
                ranks_norm[n] = b3 / (body / 1e6)

        if len(ranks_raw) >= 3:
            lines.append("")
            raw = " < ".join(sorted(ranks_raw, key=ranks_raw.get))
            norm = " < ".join(sorted(ranks_norm, key=ranks_norm.get))
            lines.append(f"- b3 原始排序：{raw}")
            lines.append(f"- b3 按 body 参数归一后：{norm}")
            lines.append(f"- 排序{'一致' if raw == norm else '不一致'}")
        lines.append("")

    # correlation between body size and b3 damage across all shapes
    pts = []
    for n, (tier, total, emb, body) in info.items():
        v = [r["delta_loss"] for r in rows if r["shape"] == n and r["body_bits"] == 3 and r["embed_bits"] == 8]
        if v:
            pts.append((body / 1e6, statistics.mean(v), n))
    if len(pts) >= 4:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        vx = sum((x - mx) ** 2 for x in xs) ** 0.5
        vy = sum((y - my) ** 2 for y in ys) ** 0.5
        r = cov / (vx * vy) if vx and vy else float("nan")
        lines += ["## body 参数与 b3 损伤的相关", "", f"- 点：{len(pts)}", f"- Pearson r = {r:+.3f}"]
        lines.append("- 负相关意味着 body 越大、被 3 位损伤越多，宽形状的优势可能部分来自 body 更小")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
