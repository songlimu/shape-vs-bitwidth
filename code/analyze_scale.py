"""E_S / E_B / R per scale and budget from eval_summary.json.

Pre-registered estimator (2026-12-12):
  E_S = std(ddof=1) of the per-shape **seed-mean** 8-bit val loss
  E_B = mean over seeds of mean_s(L4 - L8)
  R   = E_S / E_B
The older "std within each seed, then average" estimator is also printed
(E_S_per_seed) because it carries a systematic ~+10% upward bias on the
matched 3-shape ladder.

Matched ladder (primary): per scale, the shapes closest to d/L = {10, 32, 50}.
Eval rows are deduplicated on (tier, shape, seed, budget, bits, group_size),
keeping the last write, so re-running eval_en does not double count.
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

p = argparse.ArgumentParser()
p.add_argument("--eval", default=os.path.join(BASE, "results_en", "eval_summary.json"))
p.add_argument("--json", default=None, help="optional output json path")
p.add_argument("--layout", choices=["flat", "row"], default="row",
               help="which quantization layout to analyze")
p.add_argument("--lr-mult", type=float, default=None,
               help="override the per-tier grid lr-mult (default: 1M 1.0, 3M 0.5, 10M from --lr-mult)")
args = p.parse_args()

GRID_LR = {1_000_000: 1.0, 3_000_000: 0.5}

rows = json.load(open(args.eval, encoding="utf-8"))
rows = [r for r in rows if r.get("layout", "flat") == args.layout]


def tier_lr(tier):
    return args.lr_mult if args.lr_mult is not None else GRID_LR.get(tier, 1.0)


rows = [r for r in rows if abs(r.get("lr_mult", 1.0) - tier_lr(r["tier"])) < 1e-9]
ded = {}
for r in rows:
    key = (r["tier"], r["shape"], r["seed"], r["budget"],
           r["body_bits"], r["embed_bits"], r.get("group_size"),
           r.get("layout", "flat"), r.get("lr_mult", 1.0))
    ded[key] = r
rows = list(ded.values())


def metrics(tier, budget, shapes):
    sel = [r for r in rows if r["tier"] == tier and r["budget"] == budget
           and r["shape"] in shapes]
    seeds = sorted({r["seed"] for r in sel})
    per_seed_std = []
    by_shape = {s: [] for s in shapes}
    e_b = []
    for seed in seeds:
        l8 = {r["shape"]: r["val_loss"] for r in sel
              if r["seed"] == seed and r["body_bits"] == 8 and r["embed_bits"] == 8}
        if len(l8) < len(shapes):
            continue
        per_seed_std.append(st.stdev(l8.values()))
        for s, v in l8.items():
            by_shape[s].append(v)
        deltas = [r["val_loss"] - l8[r["shape"]] for r in sel
                  if r["seed"] == seed and r["body_bits"] == 4 and r["embed_bits"] == 4]
        if deltas:
            e_b.append(st.mean(deltas))
    if not per_seed_std:
        return None
    seed_mean = {s: st.mean(v) for s, v in by_shape.items() if v}
    es = st.stdev(seed_mean.values()) if len(seed_mean) > 1 else float("nan")
    eb = st.mean(e_b) if e_b else float("nan")
    return dict(E_S=es, E_S_per_seed=st.mean(per_seed_std),
                E_B=eb, R=es / eb if eb else None,
                mean_val=st.mean(seed_mean.values()), n_shapes=len(seed_mean))


tiers = sorted({r["tier"] for r in rows})
print(f"{'tier':>5} {'budget':>6} {'E_S':>7} {'E_S_ps':>7} {'E_B':>7} {'R':>5} "
      f"{'mean_val':>8} {'n':>3}")
out = []
for tier in tiers:
    budgets = sorted({r["budget"] for r in rows if r["tier"] == tier})
    for b in budgets:
        shapes = sorted({r["shape"] for r in rows
                         if r["tier"] == tier and r["budget"] == b and r["body_bits"] == 8})
        m = metrics(tier, b, shapes)
        if not m:
            continue
        rec = dict(tier=tier, budget=b, **m)
        if m["n_shapes"] != 5:
            print(f"WARNING: tier={tier/1e6:.0f}M b={b:g} has {m['n_shapes']} shapes, expected 5")
        out.append(rec)
        print(f"{tier/1e6:>4.0f}M {b:>6g} {m['E_S']:>7.4f} {m['E_S_per_seed']:>7.4f} "
              f"{m['E_B']:>7.4f} {m['R']:>5.2f} {m['mean_val']:>8.3f} {m['n_shapes']:>3d}")

print("\n=== matched 3-shape ladder (primary) ===")
print(f"{'tier':>5} {'budget':>6} {'E_S':>7} {'E_S_ps':>7} {'E_B':>7} {'R':>5}")
ladder_out = []
for tier, shapes in LADDER.items():
    budgets = sorted({r["budget"] for r in rows if r["tier"] == tier})
    for b in budgets:
        have = {r["shape"] for r in rows if r["tier"] == tier and r["budget"] == b
                and r["body_bits"] == 8}
        if not set(shapes) <= have:
            continue
        m = metrics(tier, b, shapes)
        if not m:
            continue
        ladder_out.append(dict(tier=tier, budget=b, **m))
        print(f"{tier/1e6:>4.0f}M {b:>6g} {m['E_S']:>7.4f} {m['E_S_per_seed']:>7.4f} "
              f"{m['E_B']:>7.4f} {m['R']:>5.2f}")

print("\n=== shape ranking at the largest budget (8-bit, seed mean) ===")
for tier in tiers:
    b = max({r["budget"] for r in rows if r["tier"] == tier})
    sel = [r for r in rows if r["tier"] == tier and r["budget"] == b
           and r["body_bits"] == 8 and r["embed_bits"] == 8]
    by_shape = {}
    for r in sel:
        by_shape.setdefault(r["shape"], []).append(r["val_loss"])
    ranking = sorted(((st.mean(v), s) for s, v in by_shape.items()))
    print(f"{tier/1e6:.0f}M b{b:g}: " + "  ".join(f"{s}={v:.4f}" for v, s in ranking))

if args.json:
    json.dump({"all": out, "matched3": ladder_out}, open(args.json, "w"),
              ensure_ascii=False, indent=2)
    print(f"\nwrote {args.json}")
