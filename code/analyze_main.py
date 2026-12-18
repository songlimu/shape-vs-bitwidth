"""Analyse the main grid.

Reads results_main/eval_summary.json, writes results_main/analysis.md.

- multiple seeds are averaged per configuration before anything is paired, so
  the CIs carry seed noise as well as window noise;
- paired bootstrap CIs over validation windows for every delta and adjacent
  shape gaps (same windows for all configs, so differences are paired);
- iso-storage matching with a 5% size tolerance, following Iso-Memory;
- MLP-ratio covariate check, since parameter alignment nudges r by up to 7%;
- tokens-per-parameter-byte, the statistic used by Dremov et al.

Main ladder uses body bits with embed 8. FP16 is body 16 / embed 16. The
body-4/embed-16 control and body-16/embed-8 row are excluded from the ladder
and reported only where noted.
"""
import json
import os
from collections import defaultdict

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "results_main")
SUMMARY = os.path.join(OUT, "eval_summary.json")
REPORT = os.path.join(OUT, "analysis.md")

BITS_FOR_DECOMP = [8, 6, 4, 3]
FAMILY_ORDER = ["deep", "mid", "wide"]
NBOOT = 2000
RNG = np.random.default_rng(20261130)


def boot_ci(x, alpha=0.05):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    idx = RNG.integers(0, n, size=(NBOOT, n))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(
        np.percentile(means, 100 * (1 - alpha / 2))
    )


def family(name):
    return name.split("_")[1]


def main():
    rows = json.load(open(SUMMARY, encoding="utf-8"))
    # (shape, body_bits, embed_bits) -> {seed: row}
    by_cfg = defaultdict(dict)
    for r in rows:
        by_cfg[(r["shape"], r["body_bits"], r["embed_bits"])][r["seed"]] = r

    def rows_of(shape, bits, emb=8):
        return by_cfg.get((shape, bits, emb), {})

    def mean_metric(shape, bits, emb, key):
        rs = rows_of(shape, bits, emb)
        vals = [r[key] for r in rs.values() if r.get(key) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    def seeds_of(shape, bits, emb=8):
        return sorted(rows_of(shape, bits, emb))

    def delta_windows(shape, bits):
        """Per-window loss gap vs FP16, averaged over seeds that have both.

        Every seed is evaluated on the same fixed window layout, so the gaps
        line up elementwise and can be averaged before bootstrapping.
        """
        fp = rows_of(shape, 16, 16)
        q = rows_of(shape, bits, 8)
        dws = []
        for seed in sorted(set(fp) & set(q)):
            a = fp[seed].get("window_losses")
            b = q[seed].get("window_losses")
            if a and b and len(a) == len(b):
                dws.append(np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64))
        if not dws:
            return None
        return np.mean(dws, axis=0)

    def mean_delta(shape, bits):
        fp = rows_of(shape, 16, 16)
        q = rows_of(shape, bits, 8)
        vals = [q[s]["delta_loss"] for s in sorted(set(fp) & set(q)) if q[s].get("delta_loss") is not None]
        return float(np.mean(vals)) if vals else float("nan")

    tiers = sorted({r["tier"] for r in rows})
    lines = ["# Main grid analysis", ""]
    lines.append(f"Rows: {len(rows)}. Ladder: body bits with embed 8; FP16 is body 16 / embed 16.")
    lines.append("Seeds are averaged per configuration first; CIs are paired bootstrap over validation windows, "
                 "2000 resamples, 95%, and include seed noise.")
    lines += ["", "Seed coverage (FP16 rows per shape):"]
    for tier in tiers:
        shapes = sorted({r["shape"] for r in rows if r["tier"] == tier},
                        key=lambda s: (FAMILY_ORDER.index(family(s)), s))
        lines.append(f"- {tier/1e6:.0f}M: " + ", ".join(f"{s} x{len(seeds_of(s, 16, 16))}" for s in shapes))

    for tier in tiers:
        tier_rows = [r for r in rows if r["tier"] == tier]
        shapes = sorted({r["shape"] for r in tier_rows}, key=lambda s: (FAMILY_ORDER.index(family(s)), s))
        lines += ["", f"## Tier {tier/1e6:.0f}M", ""]
        header = "| shape | d/L | r | FP16 loss | " + " | ".join(f"b{b} Δ [CI]" for b in [8, 6, 4, 3]) + " | b2 Δ |"
        lines.append(header)
        lines.append("|---|---|---|---|" + "---|" * 5)
        for s in shapes:
            rep = next(iter(rows_of(s, 16, 16).values()), {})
            fp_loss = mean_metric(s, 16, 16, "val_loss")
            cells = []
            for b in [8, 6, 4, 3]:
                dw = delta_windows(s, b)
                if dw is None:
                    cells.append("n/a")
                else:
                    lo, hi = boot_ci(dw)
                    cells.append(f"{dw.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
            d2 = mean_delta(s, 2)
            cells.append(f"{d2:+.3f}" if np.isfinite(d2) else "n/a")
            lines.append(
                f"| {s} | {rep.get('d_over_L', float('nan')):.1f} | {rep.get('mlp_ratio', float('nan')):.2f} | "
                f"{fp_loss:.4f} | " + " | ".join(cells) + " |"
            )

        delta = defaultdict(dict)
        for s in shapes:
            for b in BITS_FOR_DECOMP:
                if rows_of(s, b, 8) and rows_of(s, 16, 16):
                    delta[s][b] = mean_delta(s, b)
        if all(len(delta[s]) == len(BITS_FOR_DECOMP) for s in shapes):
            vals = [delta[s][b] for s in shapes for b in BITS_FOR_DECOMP]
            grand = sum(vals) / len(vals)
            shape_mean = {s: np.mean([delta[s][b] for b in BITS_FOR_DECOMP]) for s in shapes}
            bit_mean = {b: np.mean([delta[s][b] for s in shapes]) for b in BITS_FOR_DECOMP}
            ss_shape = len(BITS_FOR_DECOMP) * sum((shape_mean[s] - grand) ** 2 for s in shapes)
            ss_bit = len(shapes) * sum((bit_mean[b] - grand) ** 2 for b in BITS_FOR_DECOMP)
            ss_int = sum(
                (delta[s][b] - shape_mean[s] - bit_mean[b] + grand) ** 2
                for s in shapes
                for b in BITS_FOR_DECOMP
            )
            total = ss_shape + ss_bit + ss_int
            if total > 0:
                lines += [
                    "",
                    f"Variance shares: shape {ss_shape/total:.1%}, bit-width {ss_bit/total:.1%}, "
                    f"interaction {ss_int/total:.1%}.",
                    f"Main-effect spans: shape {max(shape_mean.values())-min(shape_mean.values()):.4f} nats, "
                    f"bit-width {max(bit_mean.values())-min(bit_mean.values()):.4f} nats.",
                ]

        lines += ["", "Shape ranking per bit-width (lower Δ is better), adjacent gaps with 95% CI:"]
        for b in BITS_FOR_DECOMP:
            if not all(b in delta[s] for s in shapes):
                continue
            order = sorted(shapes, key=lambda s: delta[s][b])
            lines.append(f"- b{b}: " + " < ".join(order))
            for a, c in zip(order, order[1:]):
                da = delta_windows(a, b)
                dc = delta_windows(c, b)
                if da is not None and dc is not None:
                    diff = dc - da
                    lo, hi = boot_ci(diff)
                    sig = " *" if (lo > 0 or hi < 0) else ""
                    lines.append(f"    {a} vs {c}: {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}")

    # cross-tier best family
    lines += ["", "## Cross-tier best family per bit-width", ""]
    lines.append("| bits | " + " | ".join(f"{t/1e6:.0f}M" for t in tiers) + " |")
    lines.append("|---|" + "---|" * len(tiers))
    for b in BITS_FOR_DECOMP + [2]:
        cells = []
        for tier in tiers:
            emb = 16 if b == 16 else 8
            cand = [
                (mean_metric(r["shape"], b, emb, "delta_loss"), r["shape"])
                for r in tier_rows
                if r["tier"] == tier and r["body_bits"] == b and r["embed_bits"] == emb
            ]
            cand = [c for c in cand if np.isfinite(c[0])]
            cells.append(min(cand)[1] if cand else "n/a")
        lines.append(f"| b{b} | " + " | ".join(cells) + " |")

    # MLP ratio covariate: one point per (tier, shape, bit), seeds averaged
    records = []
    tier_mean = defaultdict(list)
    for tier in tiers:
        for s in sorted({r["shape"] for r in rows if r["tier"] == tier}):
            for b in (4, 3):
                if not (rows_of(s, b, 8) and rows_of(s, 16, 16)):
                    continue
                r_val = next(iter(rows_of(s, 16, 16).values())).get("mlp_ratio")
                records.append((s, tier, r_val, mean_delta(s, b)))
                tier_mean[tier].append(mean_delta(s, b))
    tier_mean = {t: float(np.mean(v)) for t, v in tier_mean.items()}
    if len(records) >= 5:
        xs = np.array([x[2] for x in records])
        ys = np.array([x[3] - tier_mean[x[1]] for x in records])
        r = float(np.corrcoef(xs, ys)[0, 1])
        perm = [np.corrcoef(xs, RNG.permutation(ys))[0, 1] for _ in range(5000)]
        p = float(np.mean(np.abs(perm) >= abs(r)))
        lines += [
            "",
            "## MLP-ratio covariate",
            f"Tier-centered Δ (4/3-bit average) vs MLP ratio: Pearson r = {r:+.3f}, n = {len(records)}, "
            f"permutation p = {p:.3f}.",
        ]

    # iso-storage matches, main ladder plus FP16 only, losses averaged over seeds
    pts = []
    for size_bits, emb in [(16, 16), (8, 8), (6, 8), (4, 8), (3, 8), (2, 8)]:
        for shape in sorted({r["shape"] for r in rows}):
            rs = rows_of(shape, size_bits, emb)
            if not rs:
                continue
            rep = next(iter(rs.values()))
            label = f"{shape} fp16" if size_bits == 16 else f"{shape} b{size_bits}"
            pts.append(dict(size=rep["size_mb"], loss=mean_metric(shape, size_bits, emb, "val_loss"),
                            label=label, bits=size_bits))
    pairs = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            a, b = pts[i], pts[j]
            if a["bits"] == b["bits"]:
                continue
            if abs(a["size"] - b["size"]) / min(a["size"], b["size"]) <= 0.05:
                pairs.append((min(a["size"], b["size"]), a, b))
    pairs.sort(key=lambda x: x[0])
    lines += ["", "## Iso-storage matches (size within 5%, different bit-widths)", ""]
    lines.append("| size MB | config A | loss A | config B | loss B | winner |")
    lines.append("|---|---|---|---|---|---|")
    seen = set()
    shown = 0
    for sz, a, b in pairs:
        key = tuple(sorted([a["label"], b["label"]]))
        if key in seen:
            continue
        seen.add(key)
        winner = a["label"] if a["loss"] < b["loss"] else b["label"]
        lines.append(f"| {sz:.1f} | {a['label']} | {a['loss']:.4f} | {b['label']} | {b['loss']:.4f} | {winner} |")
        shown += 1
        if shown >= 25:
            break

    # tokens per parameter-byte
    lines += ["", "## Tokens per parameter-byte (Dremov et al.)", ""]
    lines.append("| tier | bits | size MB | tokens / (params × bytes) |")
    lines.append("|---|---|---|---|")
    for tier in tiers:
        cand = [r for r in rows if r["tier"] == tier]
        r0 = cand[0]
        tokens = r0["tier"] * 10
        for b in [16, 8, 4, 2]:
            emb = 16 if b == 16 else 8
            row = next((r for r in cand if r["body_bits"] == b and r["embed_bits"] == emb), None)
            if row:
                val = tokens / (row["params"] * b / 8)
                lines.append(f"| {tier/1e6:.0f}M | {b} | {row['size_mb']:.1f} | {val:.1f} |")

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
