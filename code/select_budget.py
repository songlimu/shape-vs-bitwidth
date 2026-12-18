"""Byte-budget selection from eval_summary.json.

For a fixed training budget (bytes per parameter), every (tier, shape, bits)
configuration has a stored size and a validation loss. This script builds the
size-loss Pareto frontier and, for each storage budget, reports:

  opt   the lowest loss achievable within the budget (joint choice)
  H8    always 8-bit, pick the best shape that fits (architecture first)
  H4    always 4-bit, pick the best shape that fits

H8/H4 regrets quantify what refusing to consider the other bit width costs.
Shape spread at fixed (tier, bits) is printed to show how much shape choice
matters once size is fixed.

Usage:
    python select_budget.py --eval results_en/eval_summary.json \
        --layout row --budget 2000 --lr-by-tier 1M:1.0,3M:0.5
"""
import argparse
import json
import os
import statistics as st

p = argparse.ArgumentParser()
p.add_argument("--eval", default="results_en/eval_summary.json")
p.add_argument("--layout", choices=["row", "flat"], default="row")
p.add_argument("--budget", type=float, default=2000)
p.add_argument("--lr-by-tier", default="1M:1.0,3M:0.5")
p.add_argument("--json", default=None)
args = p.parse_args()

lr_map = {}
for part in args.lr_by_tier.split(","):
    k, v = part.split(":")
    lr_map[int(float(k.rstrip("Mm")) * 1e6)] = float(v)

rows = json.load(open(args.eval, encoding="utf-8"))
rows = [r for r in rows if r.get("layout", "flat") == args.layout
        and abs(r["budget"] - args.budget) < 1e-9]
rows = [r for r in rows
        if r["tier"] not in lr_map
        or abs(r.get("lr_mult", 1.0) - lr_map[r["tier"]]) < 1e-9]

cells = {}
for r in rows:
    k = (r["tier"], r["shape"], r["body_bits"])
    c = cells.setdefault(k, {"loss": [], "size": []})
    c["loss"].append(r["val_loss"])
    c["size"].append(r["size_mb"])
points = []
for (tier, shape, bits), c in cells.items():
    if len(c["loss"]) < 3:
        continue
    points.append({
        "tier": tier, "shape": shape, "bits": bits,
        "loss": st.mean(c["loss"]), "size": st.mean(c["size"]),
        "n": len(c["loss"]),
    })
points.sort(key=lambda x: (x["size"], x["loss"]))

print(f"budget={args.budget:g} b/p  layout={args.layout}  "
      f"points={len(points)}")
print(f"{'size_MB':>8} {'tier':>5} {'bits':>4} {'shape':>8} {'loss':>8}")
for x in points:
    print(f"{x['size']:8.3f} {x['tier']/1e6:5.0f}M {x['bits']:4d} "
          f"{x['shape']:>8} {x['loss']:8.4f}")

front, best = [], float("inf")
for x in points:
    if x["loss"] < best - 1e-12:
        front.append(x)
        best = x["loss"]
print("\nPareto frontier (higher size buys lower loss)")
for x in front:
    print(f"{x['size']:8.3f} MB  {x['tier']/1e6:>3.0f}M {x['bits']}bit "
          f"{x['shape']:>8}  loss={x['loss']:.4f}")

grid = [0.25, 0.3, 0.38, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0,
        2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
print("\nbudget  optimal(tier/bits/shape, loss)   "
      "H8 loss/regret      H4 loss/regret")
out = []
for S in grid:
    feas = [x for x in points if x["size"] <= S + 1e-9]
    if not feas:
        continue
    opt = min(feas, key=lambda x: x["loss"])
    h8 = [x for x in feas if x["bits"] == 8]
    h4 = [x for x in feas if x["bits"] == 4]
    h8 = min(h8, key=lambda x: x["loss"]) if h8 else None
    h4 = min(h4, key=lambda x: x["loss"]) if h4 else None
    s8 = (f"{h8['loss']:.4f}/{h8['loss']-opt['loss']:+.4f}"
          if h8 else "NA")
    s4 = (f"{h4['loss']:.4f}/{h4['loss']-opt['loss']:+.4f}"
          if h4 else "NA")
    rec = {"budget_MB": S, "opt": opt,
           "H8": dict(h8, regret=h8["loss"] - opt["loss"]) if h8 else None,
           "H4": dict(h4, regret=h4["loss"] - opt["loss"]) if h4 else None}
    out.append(rec)
    print(f"{S:6.2f}  {opt['tier']/1e6:>3.0f}M {opt['bits']}bit "
          f"{opt['shape']:>8} {opt['loss']:.4f}       {s8:<18} {s4}")

print("\nshape spread at fixed size (8-bit, seed mean)")
for tier in sorted({x["tier"] for x in points}):
    vals = [(x["loss"], x["shape"]) for x in points
            if x["tier"] == tier and x["bits"] == 8]
    if len(vals) < 2:
        continue
    vals.sort()
    print(f"  {tier/1e6:>3.0f}M: best {vals[0][1]} {vals[0][0]:.4f}, "
          f"worst {vals[-1][1]} {vals[-1][0]:.4f}, "
          f"spread {vals[-1][0]-vals[0][0]:.4f}")

if args.json:
    json.dump({"points": points, "frontier": front, "budgets": out},
              open(args.json, "w"), ensure_ascii=False, indent=2)
    print("wrote", args.json)
