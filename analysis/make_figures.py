"""Generate paper-ready figures for the shape-vs-bitwidth study."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
res = json.load(open(os.path.join(HERE, "analysis_results.json"), encoding="utf-8"))

# Fig 1: R_match3 vs scale with bootstrap 95% CI
fig, ax = plt.subplots(figsize=(5.2, 3.8))
tiers = [1, 3, 10]
pts, lo, hi = [], [], []
for t in tiers:
    rec = res["matched3_b2000"][str(t * 1000000)]
    pts.append(rec["R"])
    ci = rec["bootstrap"]["R_ci"]
    lo.append(rec["R"] - ci[0])
    hi.append(ci[1] - rec["R"])
ax.errorbar(tiers, pts, yerr=[lo, hi], fmt="o-", capsize=4, color="#2b6cb0")
for x, y in zip(tiers, pts):
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=9)
ax.set_xscale("log")
ax.set_xticks(tiers)
ax.set_xticklabels(["1M", "3M", "10M"])
ax.set_xlabel("Model scale (params)")
ax.set_ylabel(r"$R = E_S / E_B$  (matched 3-shape ladder, 2000 b/p)")
ax.set_title("Ratio of shape effect to bit-width effect vs scale (95% CI)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_R_match3_vs_scale.png"), dpi=200)
plt.close(fig)

# Fig 2: E_S, E_B, R vs budget (1M full5 and 3M match3)
allm = res["all"]
cols = {1000000: "#2b6cb0", 3000000: "#dd6b20"}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for tier, col in cols.items():
    recs = [r for r in allm if r["tier"] == tier and (
        (tier == 1000000 and r["budget"] <= 2000) or
        (tier == 3000000 and r["n_shapes"] == 3))]
    b = [r["budget"] for r in recs]
    for ax, key, lab in zip(axes, ["E_S", "E_B", "R"], ["E_S (8-bit)", "E_B (8->4)", "R = E_S/E_B"]):
        ax.plot(b, [r[key] for r in recs], "o-", color=col, label=f"{tier//1000000}M")
        ax.set_xscale("log")
        ax.set_xlabel("Training budget (bytes/param)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
axes[0].legend()
axes[0].set_title("Shape effect E_S vs budget")
axes[1].set_title("Bit-width effect E_B vs budget")
axes[2].set_title("Ratio R vs budget")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_effects_vs_budget.png"), dpi=200)
plt.close(fig)

# Fig 3: shape ranking by 8-bit loss at 2000 b/p
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, tier in zip(axes, [1000000, 3000000, 10000000]):
    tab = res["ranking_b2000"][str(tier)]["table"]
    order = res["ranking_b2000"][str(tier)]["order"]
    vals = [tab[s]["L8"] for s in order]
    ax.bar(range(len(order)), vals, color="#4c78a8")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("8-bit val loss (2000 b/p)")
    ax.set_title(f"{tier//1000000}M shape ranking (best -> worst)")
    m = sum(vals) / len(vals)
    ax.set_ylim(m - 0.03, max(vals) + 0.02 * max(vals))
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_shape_ranking_2000.png"), dpi=200)
plt.close(fig)

# Fig 4: Pareto frontier at budget 2000
sel = json.load(open(os.path.join(HERE, "selection_b2000.json"), encoding="utf-8"))
# inspect structure: accept dict with frontier list or reconstruct from eval merged
merged = json.load(open(os.path.join(HERE, "..", "01_合并评测数据", "eval_summary_all.json"), encoding="utf-8"))
from collections import defaultdict
import statistics as st
lr = {1000000: 1.0, 3000000: 0.5, 10000000: 0.125}
by_run = defaultdict(dict)
meta = {}
for r in merged:
    if r.get("layout") == "row" and r["budget"] == 2000 and abs(r.get("lr_mult", 1.0) - lr[r["tier"]]) < 1e-9:
        key = (r["tier"], r["shape"], r["body_bits"])
        by_run[key][r["seed"]] = r["val_loss"]
        meta[key] = (r["size_mb"], r["seed"])
pts = []
for k, v in by_run.items():
    if len(v) == 3 and len({(k[0], k[1], k[2], sd) for sd in v}) == 3 and k[2] in (2, 3, 4, 8):
        # count seeds per bits via by_run collection already keyed bits; require consistent? just mean
        pass
# gather (tier, shape, bits): mean over seeds (all three bits rows exist)
tab = defaultdict(dict)
for r in merged:
    if r.get("layout") == "row" and r["budget"] == 2000 and abs(r.get("lr_mult", 1.0) - lr[r["tier"]]) < 1e-9:
        tab[(r["tier"], r["shape"], r["body_bits"])].setdefault("loss", []).append(r["val_loss"])
        tab[(r["tier"], r["shape"], r["body_bits"])]["size"] = r["size_mb"]
for k, d in tab.items():
    if len(d.get("loss", [])) >= 1:
        pts.append((d["size"], st.mean(d["loss"]), k))
pts.sort()
frontier = []
best = 1e9
for sz, loss, k in pts:
    if loss < best - 1e-12:
        frontier.append((sz, loss, k))
        best = loss
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, alpha=0.35, color="#9aa5b1", label="all configs")
ax.plot([p[0] for p in frontier], [p[1] for p in frontier], "o-", color="#c53030", label="Pareto frontier")
for sz, loss, k in frontier:
    if k[2] in (8, 4) and sz > 0.45:
        ax.annotate(f"{k[0]//1000000}M/{k[1]}/{k[2]}b", (sz, loss), fontsize=7, xytext=(4, -8),
                    textcoords="offset points")
ax.set_xscale("log")
ax.set_xlabel("Stored size (MB)")
ax.set_ylabel("8-bit / 4-bit / 3-bit / 2-bit val loss (2000 b/p)")
ax.set_title("Size-loss Pareto frontier (row layout, 2000 b/p)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_pareto_frontier.png"), dpi=200)
plt.close(fig)

print("figures written to", OUT)
