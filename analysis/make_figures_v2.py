# -*- coding: utf-8 -*-
"""Paper figures v2 (agreed口径, 2026-12-18). Reads the 2026-12-18 material pack."""
import collections
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "figures")
os.makedirs(OUT, exist_ok=True)

PACK = r"D:\claude_shujv\小模型形状量化\论文材料_20261218"
DATA = os.path.join(PACK, "01_合并评测数据", "eval_summary_all.json")
RES = os.path.join(PACK, "03_分析结果", "analysis_results.json")

raw = json.load(open(DATA, encoding="utf-8"))
res = json.load(open(RES, encoding="utf-8"))
LR = {1_000_000: 1.0, 3_000_000: 0.5, 10_000_000: 0.125}
LADDER = {1_000_000: ["e1_d11", "e1_d32", "e1_d53"],
          3_000_000: ["e3_d09", "e3_d32", "e3_d45"],
          10_000_000: ["e10_d09", "e10_d32", "e10_d59"]}
TIER_LAB = {1_000_000: "1M", 3_000_000: "3M", 10_000_000: "10M"}


def pull(tier, budget, shapes=None):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    meta = {}
    for r in raw:
        if r.get("layout") != "row" or r["tier"] != tier or float(r["budget"]) != float(budget):
            continue
        if abs(float(r.get("lr_mult", 1.0)) - LR[tier]) > 1e-9:
            continue
        if shapes and r["shape"] not in shapes:
            continue
        d[r["shape"]][r["seed"]][r["body_bits"]] = r["val_loss"]
        meta[r["shape"]] = r["d_over_L"]
    return d, meta


def metrics(tier, budget, shapes=None):
    d, meta = pull(tier, budget, shapes)
    sm = {s: st.mean(v[sd][8] for sd in v if 8 in v[sd]) for s, v in d.items() if any(8 in v[sd] for sd in v)}
    if len(sm) < 2:
        return None
    es = st.stdev(sm.values())
    drops = [v[sd][4] - v[sd][8] for v in d.values() for sd in v if 8 in v[sd] and 4 in v[sd]]
    eb = st.mean(drops)
    xs = [math.log10(meta[s]) for s in sm]
    ys = [sm[s] for s in sm]
    xm, ym = st.mean(xs), st.mean(ys)
    b = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
    seed_sd = {s: st.stdev([v[sd][8] for sd in v]) for s, v in d.items() if sum(1 for sd in v if 8 in v[sd]) > 1}
    return dict(E_S=es, E_B=eb, R=es / eb, b=b, b_over_EB=b / eb, L8=sm, seed_sd=seed_sd)


# ---------------------------------------------------------------- fig 1
tiers = [1_000_000, 3_000_000, 10_000_000]
xlab = [TIER_LAB[t] for t in tiers]
m3 = {t: metrics(t, 2000.0, LADDER[t]) for t in tiers}
m5 = {t: metrics(t, 2000.0) for t in tiers}

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))
# (a) pre-registered R_match3 with re-sampling interval
ax = axes[0]
pts = [m3[t]["R"] for t in tiers]
ci = [res["matched3_b2000"][str(t)]["bootstrap"]["R_ci"] for t in tiers]
lo = [p - c[0] for p, c in zip(pts, ci)]
hi = [c[1] - p for p, c in zip(pts, ci)]
ax.errorbar(range(3), pts, yerr=[lo, hi], fmt="o-", capsize=4, color="#2b6cb0", lw=1.6)
for i, p in enumerate(pts):
    ax.annotate(f"{p:.3f}", (i, p), textcoords="offset points",
                xytext=((8, -3) if i == 0 else ((8, 8) if i == 1 else (-36, -3))), fontsize=9, color="#2b6cb0")
ax.set_xticks(range(3)); ax.set_xticklabels(xlab)
ax.set_ylabel(r"$R_{\mathrm{match3}} = E_S / E_B$")
ax.set_title("(a) Pre-specified R (3-shape ladder)")
ax.set_ylim(0, 0.16)
ax.grid(alpha=0.3)
# (b) R_full5
ax = axes[1]
pts5 = [m5[t]["R"] for t in tiers]
ax.plot(range(3), pts5, "s-", color="#dd6b20", lw=1.6)
for i, p in enumerate(pts5):
    ax.annotate(f"{p:.3f}", (i, p), textcoords="offset points", xytext=(8, 3), fontsize=9, color="#dd6b20")
ax.set_xticks(range(3)); ax.set_xticklabels(xlab)
ax.set_ylabel(r"$R_{\mathrm{full5}} = E_S / E_B$")
ax.set_title("(b) Full 5-shape grid (auxiliary)")
ax.set_ylim(0, 0.30)
ax.grid(alpha=0.3)
# (c) span-free auxiliary b / E_B
ax = axes[2]
ax.plot(range(3), [m3[t]["b_over_EB"] for t in tiers], "o-", color="#2b6cb0", label="$b/E_B$, ladder")
ax.plot(range(3), [m5[t]["b_over_EB"] for t in tiers], "s--", color="#dd6b20", label="$b/E_B$, full 5")
for i, t in enumerate(tiers):
    ax.annotate(f"{m3[t]['b_over_EB']:.3f}", (i, m3[t]["b_over_EB"]), textcoords="offset points",
                xytext=(0, 8), fontsize=8, color="#2b6cb0", ha="center")
    ax.annotate(f"{m5[t]['b_over_EB']:.3f}", (i, m5[t]["b_over_EB"]), textcoords="offset points",
                xytext=(0, -14), fontsize=8, color="#dd6b20", ha="center")
ax.set_xticks(range(3)); ax.set_xticklabels(xlab)
ax.set_ylabel(r"$b / E_B$  (b: slope vs $\log_{10} d/L$)")
ax.set_title("(c) Span-free auxiliary: slope per decade")
ax.set_ylim(0, 0.72)
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.3)
fig.suptitle("Ratio of shape effect to bit-width effect at 2000 bytes/param (row quantisation, 3 seeds)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_R_vs_scale.png"), dpi=300)
plt.close(fig)
print("fig1 done")
print("R_match3:", {TIER_LAB[t]: round(m3[t]["R"], 4) for t in tiers})
print("R_full5 :", {TIER_LAB[t]: round(m5[t]["R"], 4) for t in tiers})
print("b/E_B m3:", {TIER_LAB[t]: round(m3[t]["b_over_EB"], 4) for t in tiers})
print("b/E_B f5:", {TIER_LAB[t]: round(m5[t]["b_over_EB"], 4) for t in tiers})

# ---------------------------------------------------------------- fig 2
curves = []
for tier, shapes, style, label in [
    (1_000_000, None, dict(color="#2b6cb0", ls="-", marker="o"), "1M, full 5 shapes"),
    (1_000_000, LADDER[1_000_000], dict(color="#2b6cb0", ls="--", marker="o", mfc="white"), "1M, ladder (3 shapes)"),
    (3_000_000, LADDER[3_000_000], dict(color="#dd6b20", ls="-", marker="s"), "3M, ladder (3 shapes)"),
    (10_000_000, LADDER[10_000_000], dict(color="#2f855a", ls="-", marker="^"), "10M, ladder (3 shapes)"),
]:
    budgets = sorted({float(r["budget"]) for r in raw
                      if r.get("layout") == "row" and r["tier"] == tier
                      and abs(float(r.get("lr_mult", 1.0)) - LR[tier]) < 1e-9})
    xs, es, eb, rr = [], [], [], []
    for b in budgets:
        m = metrics(tier, b, shapes)
        if m is None:
            continue
        xs.append(b); es.append(m["E_S"]); eb.append(m["E_B"]); rr.append(m["R"])
    curves.append((label, style, xs, es, eb, rr))

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))
for ax, idx, ylab in zip(axes, [3, 4, 5], ["E_S (8-bit, nats/byte)", "E_B (8->4 bit, nats/byte)", "R = E_S / E_B"]):
    for label, style, xs, es, eb, rr in curves:
        vals = {3: es, 4: eb, 5: rr}[idx]
        ax.plot(xs, vals, label=label, **style)
    ax.set_xscale("log")
    ax.set_xlabel("Training budget (bytes / parameter)")
    ax.set_ylabel(ylab)
    ax.grid(alpha=0.3)
axes[0].set_title("(a) Shape effect")
axes[1].set_title("(b) Bit-width effect")
axes[2].set_title("(c) Ratio")
axes[2].legend(fontsize=7, frameon=False, loc="upper right")
fig.suptitle("Effect sizes vs training budget (row quantisation; ladder = pre-specified 3 shapes per tier)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_effects_vs_budget.png"), dpi=300)
plt.close(fig)
print("fig2 done")

# ---------------------------------------------------------------- fig 3
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8))
for ax, tier in zip(axes, tiers):
    m = metrics(tier, 2000.0)
    order = sorted(m["L8"], key=m["L8"].get)
    vals = [m["L8"][s] for s in order]
    errs = [m["seed_sd"].get(s, 0.0) for s in order]
    ax.bar(range(len(order)), vals, color="#4c78a8", yerr=errs, capsize=3,
           error_kw=dict(ecolor="#2d3748", lw=1))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("8-bit validation loss (nats/byte)")
    ax.set_title(f"{TIER_LAB[tier]} at 2000 bytes/param")
    mean = sum(vals) / len(vals)
    ax.set_ylim(mean - 0.04, max(vals) + 0.025)
    for i, v in enumerate(vals):
        ax.text(i, v + errs[i] + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=7)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Shape ranking at 2000 bytes/param (mean of 3 seeds; error bars = 1 s.d. across seeds)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_shape_ranking_2000.png"), dpi=300)
plt.close(fig)
print("fig3 done")

# ---------------------------------------------------------------- fig 4
tab = collections.defaultdict(list)
size = {}
for r in raw:
    if r.get("layout") != "row" or float(r["budget"]) != 2000.0:
        continue
    if abs(float(r.get("lr_mult", 1.0)) - LR[r["tier"]]) > 1e-9:
        continue
    k = (r["tier"], r["shape"], r["body_bits"])
    tab[k].append(r["val_loss"])
    size[k] = r["size_mb"]
pts = sorted([(size[k], st.mean(v), k) for k, v in tab.items()])
front, best = [], 1e9
for sz, loss, k in pts:
    if loss < best - 1e-12:
        front.append((sz, loss, k)); best = loss
colors = {8: "#2b6cb0", 4: "#dd6b20", 3: "#805ad5", 2: "#a0aec0"}
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
for ax in axes:
    for b, c in colors.items():
        xs = [p[0] for p in pts if p[2][2] == b]
        ys = [p[1] for p in pts if p[2][2] == b]
        ax.scatter(xs, ys, s=18, color=c, alpha=0.75,
                   label=(f"{b}-bit" if ax is axes[0] else "_nolegend_"))
    ax.plot([p[0] for p in front], [p[1] for p in front], "-", color="#c53030", lw=1.4,
            label=("Pareto frontier" if ax is axes[0] else "_nolegend_"), zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("Stored size (MB)")
    ax.set_ylabel("Validation loss at 2000 bytes/param (nats/byte)")
    ax.grid(alpha=0.3)
axes[0].set_title("(a) All configurations")
axes[0].legend(fontsize=7, loc="upper right")
axes[1].set_title("(b) Zoom: the 4-bit / 8-bit frontier")
axes[1].set_ylim(0.86, 1.34)
axes[1].set_xlim(0.45, 13)
key_pts = [
    (1_000_000, "e1_d11", 4), (1_000_000, "e1_d11", 8),
    (3_000_000, "e3_d45", 4), (3_000_000, "e3_d09", 8),
    (10_000_000, "e10_d09", 4), (10_000_000, "e10_d09", 8),
]
by_key = {p[2]: p for p in front}
for k in key_pts:
    if k in by_key:
        sz, loss, _ = by_key[k]
        axes[1].scatter([sz], [loss], marker="*", s=90, color="#c53030", zorder=5,
                        label=f"{TIER_LAB[k[0]]} {k[1]} {k[2]}b: {loss:.4f}")
axes[1].legend(fontsize=6.5, loc="lower left", framealpha=0.9)
fig.suptitle("Size-loss Pareto frontier at 2000 bytes/param (row quantisation, 3-seed means)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_pareto_frontier.png"), dpi=300)
plt.close(fig)
print("fig4 done")
print("frontier:", [(round(p[0], 3), round(p[1], 4), p[2]) for p in front])

# ---------------------------------------------------------------- selection table for the text
def sel(budget):
    feas = [p for p in pts if p[0] <= budget + 1e-9]
    if not feas:
        return None
    opt = min(feas, key=lambda p: p[1])
    h8 = min([p for p in feas if p[2][2] == 8] or [None], key=lambda p: p[1] if p else 1e9)
    h4 = min([p for p in feas if p[2][2] == 4] or [None], key=lambda p: p[1] if p else 1e9)
    return dict(opt=opt, h8=h8, h4=h4)

print("\nbudget  optimal                       H8 regret   H4 regret")
for b in (0.30, 0.40, 0.60, 0.90, 1.25, 1.50, 2.50, 4.00, 6.00, 12.00):
    s = sel(b)
    o = s["opt"]
    f8 = "NA" if not s["h8"] else f"{s['h8'][1]:.4f}/{s['h8'][1]-o[1]:+.4f}"
    f4 = "NA" if not s["h4"] else f"{s['h4'][1]:.4f}/{s['h4'][1]-o[1]:+.4f}"
    print(f"{b:5.2f}  {TIER_LAB[o[2][0]]:>3} {o[2][2]}b {o[2][1]:8s} {o[1]:.4f}   {f8:>16}  {f4:>16}")

