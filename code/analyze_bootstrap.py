"""Matched-ladder E_S / E_B / R with two-level bootstrap, plus figures.

Estimator (pre-registered):
  E_S = std(ddof=1) of per-shape seed-mean 8-bit val loss
  E_B = mean_seed[ mean_s(L4 - L8) ]
  R   = E_S / E_B

Bootstrap resamples shapes (with replacement) and seeds (within each drawn
shape, with replacement), 4000 reps, percentile 95% CI.

Usage:
    python analyze_bootstrap.py --eval ../results_en/eval_summary.json \
        --layout flat --lr-by-tier 1M:1.0 --figs ../results_figs
"""
import argparse
import json
import os
import statistics as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LADDER = {
    1_000_000: ["e1_d11", "e1_d32", "e1_d53"],
    3_000_000: ["e3_d09", "e3_d32", "e3_d45"],
    10_000_000: ["e10_d09", "e10_d32", "e10_d59"],
}
GRID_LR = {1_000_000: 1.0, 3_000_000: 0.5, 10_000_000: None}

p = argparse.ArgumentParser()
p.add_argument("--eval", default=os.path.join(BASE, "results_en", "eval_summary.json"))
p.add_argument("--layout", choices=["flat", "row"], default="row")
p.add_argument("--lr-by-tier", default=None,
               help="comma list like 1M:1.0,3M:0.5,10M:X; default uses GRID_LR")
p.add_argument("--reps", type=int, default=4000)
p.add_argument("--seed", type=int, default=20261212)
p.add_argument("--json", default=None)
p.add_argument("--figs", default=None, help="directory for PNG figures")
args = p.parse_args()

lr_map = dict(GRID_LR)
if args.lr_by_tier:
    for part in args.lr_by_tier.split(","):
        k, v = part.split(":")
        lr_map[int(float(k.strip().rstrip("Mm")) * 1e6)] = float(v)

rows = json.load(open(args.eval, encoding="utf-8"))
rows = [r for r in rows if r.get("layout", "flat") == args.layout]
ded = {}
for r in rows:
    key = (r["tier"], r["shape"], r["seed"], r["budget"], r["body_bits"],
           r["embed_bits"], r.get("group_size"), r.get("lr_mult", 1.0))
    ded[key] = r
rows = list(ded.values())

data = {}
for r in rows:
    lr = lr_map.get(r["tier"])
    if lr is not None and abs(r.get("lr_mult", 1.0) - lr) > 1e-9:
        continue
    data.setdefault(r["tier"], {}).setdefault(r["budget"], {}).setdefault(
        r["body_bits"], {})[(r["shape"], r["seed"])] = r["val_loss"]


def estimate(tier, budget, shapes, seeds_by_shape):
    """seeds_by_shape: list of seed lists, one per shape (already resampled)."""
    l8 = []
    e_b = []
    for shape, seeds in zip(shapes, seeds_by_shape):
        d8 = data[tier][budget][8]
        d4 = data[tier][budget][4]
        vals = [d8[(shape, s)] for s in seeds if (shape, s) in d8]
        if not vals:
            return None
        l8.append(st.mean(vals))
        ds = [d4[(shape, s)] - d8[(shape, s)] for s in seeds
              if (shape, s) in d4 and (shape, s) in d8]
        if ds:
            e_b.append(st.mean(ds))
    if len(l8) < 2 or not e_b:
        return None
    es = st.stdev(l8)
    eb = st.mean(e_b)
    return es, eb, es / eb


def bootstrap(tier, budget, shapes):
    import random
    rng = random.Random(args.seed)
    seeds = sorted({s for (sh, s) in data[tier][budget][8] if sh in shapes})
    reps = []
    for _ in range(args.reps):
        sh = [rng.choice(shapes) for _ in shapes]
        sb = [[rng.choice(seeds) for _ in seeds] for _ in sh]
        r = estimate(tier, budget, sh, sb)
        if r:
            reps.append(r)
    if not reps:
        return None
    out = []
    for i in range(3):
        vals = sorted(x[i] for x in reps)
        out.append((vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]))
    return out


def report(tier, budget, shapes, label):
    seeds = sorted({s for (sh, s) in data[tier][budget][8] if sh in shapes})
    point = estimate(tier, budget, shapes, [seeds] * len(shapes))
    if not point:
        return None
    ci = bootstrap(tier, budget, shapes)
    es, eb, r = point
    print(f"{tier/1e6:>4.0f}M b{budget:>5g} {label:8s} "
          f"E_S={es:.4f} E_B={eb:.4f} R={r:.3f} "
          f"R95=[{ci[2][0]:.3f},{ci[2][1]:.3f}]")
    return dict(tier=tier, budget=budget, ladder=label, E_S=es, E_B=eb, R=r,
                E_S_ci=ci[0], E_B_ci=ci[1], R_ci=ci[2])


out = []
for tier in sorted(data):
    budgets = sorted(data[tier])
    shapes_all = sorted({sh for b in budgets for (sh, s) in data[tier][b][8]})
    for b in budgets:
        for label, shapes in (("match3", LADDER.get(tier, shapes_all)),
                              ("full", shapes_all)):
            if not set(shapes) <= {sh for (sh, s) in data[tier][b][8]}:
                continue
            rec = report(tier, b, shapes, label)
            if rec:
                out.append(rec)

if args.json:
    json.dump(out, open(args.json, "w"), ensure_ascii=False, indent=2)
    print("wrote", args.json)

if args.figs:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib unavailable:", e)
        raise SystemExit(0)
    os.makedirs(args.figs, exist_ok=True)

    # R vs scale at b2000
    for label in ("match3", "full"):
        pts = [r for r in out if r["budget"] == 2000 and r["ladder"] == label]
        if not pts:
            continue
        xs = [r["tier"] / 1e6 for r in pts]
        ys = [r["R"] for r in pts]
        lo = [r["R"] - r["R_ci"][0] for r in pts]
        hi = [r["R_ci"][1] - r["R"] for r in pts]
        plt.figure(figsize=(4.2, 3.2))
        plt.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3)
        plt.xscale("log")
        plt.xticks(xs, [f"{x:g}M" for x in xs])
        plt.xlabel("parameters")
        plt.ylabel("R = E_S / E_B")
        plt.title(f"R at 2000 b/p ({label})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.figs, f"R_vs_scale_{label}.png"), dpi=200)
        plt.close()

    # E_S and E_B vs budget
    for tier in sorted(data):
        pts = [r for r in out if r["tier"] == tier and r["ladder"] == "full"]
        if not pts:
            continue
        pts.sort(key=lambda r: r["budget"])
        xs = [r["budget"] for r in pts]
        plt.figure(figsize=(4.2, 3.2))
        plt.plot(xs, [r["E_S"] for r in pts], marker="o", label="E_S")
        plt.plot(xs, [r["E_B"] for r in pts], marker="s", label="E_B")
        plt.xscale("log")
        plt.xlabel("bytes per parameter")
        plt.ylabel("effect size (nats/byte)")
        plt.legend()
        plt.title(f"{tier/1e6:g}M")
        plt.tight_layout()
        plt.savefig(os.path.join(args.figs, f"effects_{tier/1e6:g}M.png"), dpi=200)
        plt.close()

    # shape ranking at b2000 (8-bit seed mean)
    for tier in sorted(data):
        if 2000 not in data[tier]:
            continue
        d8 = data[tier][2000][8]
        by = {}
        for (sh, s), v in d8.items():
            by.setdefault(sh, []).append(v)
        pts = sorted((st.mean(v), sh) for sh, v in by.items())
        plt.figure(figsize=(4.6, 3.0))
        plt.barh([sh for _, sh in pts], [v for v, _ in pts])
        plt.xlabel("8-bit val loss (lower is better)")
        plt.title(f"{tier/1e6:g}M, 2000 b/p")
        plt.tight_layout()
        plt.savefig(os.path.join(args.figs, f"ranking_{tier/1e6:g}M.png"), dpi=200)
        plt.close()
    print("figures ->", args.figs)
