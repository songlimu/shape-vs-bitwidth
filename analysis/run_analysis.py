"""Offline analysis of the full English shape-vs-bitwidth study (2026-12-18).

Reads data/eval_summary_all.json and data/eval_holdout_all.json; writes
analysis_results.json and prints a report. The auxiliary sections 7-9 also
read raw backup folders (analysis/old, analysis/new) when present; these
folders are not part of the public bundle and those sections are skipped
when the folders are absent.
Pre-registered estimators (规模轴执行方案.md 2026-12-12):
  E_S = std(ddof=1) of per-shape seed-mean 8-bit row loss
  E_B = mean_seed[ mean_s(L4 - L8) ]
  R   = E_S / E_B
  R_match3 uses the matched ladder per tier; two-level bootstrap 4000 reps.
"""
import collections
import glob
import json
import math
import os
import random
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")
# Optional raw backup folders (old/ and new/) are not included in the public bundle.
OLD = os.path.join(HERE, "old")
NEW = os.path.join(HERE, "new")

LR = {1_000_000: 1.0, 3_000_000: 0.5, 10_000_000: 0.125}
LADDER = {
    1_000_000: ["e1_d11", "e1_d32", "e1_d53"],
    3_000_000: ["e3_d09", "e3_d32", "e3_d45"],
    10_000_000: ["e10_d09", "e10_d32", "e10_d59"],
}
SUB_TRIPLE = ["e1_d11", "e1_d32", "e1_d96"]

raw = json.load(open(os.path.join(DATA_DIR, "eval_summary_all.json"), encoding="utf-8"))
ded = {}
for r in raw:
    if r.get("layout") != "row":
        continue
    key = (r["tier"], r["shape"], r["seed"], float(r["budget"]),
           r["body_bits"], r["embed_bits"], r.get("group_size"),
           r.get("layout"), float(r.get("lr_mult", 1.0)))
    ded[key] = r
ROWS = list(ded.values())


def sel_rows(tier, budget, shapes=None):
    out = []
    for r in ROWS:
        if r["tier"] != tier or float(r["budget"]) != budget:
            continue
        if abs(float(r.get("lr_mult", 1.0)) - LR.get(tier, 1.0)) > 1e-9:
            continue
        if shapes is not None and r["shape"] not in shapes:
            continue
        out.append(r)
    return out


def per_shape_seed_means(tier, budget, shapes):
    """{shape: {seed: {bits: loss}}}"""
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in sel_rows(tier, budget, shapes):
        d[r["shape"]][r["seed"]][r["body_bits"]] = r["val_loss"]
    return d


def metrics(tier, budget, shapes):
    d = per_shape_seed_means(tier, budget, shapes)
    seed_mean8 = {}
    seeds = set()
    for s in shapes:
        if s not in d:
            continue
        vals = []
        for sd, bm in d[s].items():
            if 8 in bm:
                vals.append(bm[8]); seeds.add(sd)
        if vals:
            seed_mean8[s] = st.mean(vals)
    if len(seed_mean8) < 2:
        return None
    es = st.stdev(seed_mean8.values())
    # E_B / E_3 / E_2
    def mean_drop(bits):
        per_seed = []
        for sd in sorted(seeds):
            drops = []
            for s in seed_mean8:
                bm = d[s].get(sd, {})
                if 8 in bm and bits in bm:
                    drops.append(bm[bits] - bm[8])
            if drops:
                per_seed.append(st.mean(drops))
        return st.mean(per_seed) if per_seed else float("nan")
    eb = mean_drop(4)
    e3 = mean_drop(3)
    e2 = mean_drop(2)
    # per-seed std (old estimator)
    pss = []
    for sd in sorted(seeds):
        vals = [d[s][sd][8] for s in seed_mean8 if 8 in d[s].get(sd, {})]
        if len(vals) > 1:
            pss.append(st.stdev(vals))
    out = dict(E_S=es, E_S_per_seed=st.mean(pss) if pss else None,
               E_B=eb, E_3=e3, E_2=e2,
               R=(es / eb if eb and eb > 0 else None),
               E3_over_E2=(e3 / e2 if e2 and e2 > 0 else None),
               n_shapes=len(seed_mean8), seeds=sorted(seeds),
               seed_mean8=seed_mean8)
    if len(seed_mean8) >= 2:
        xs = []
        ys = []
        for r in sel_rows(tier, budget, list(seed_mean8)):
            if r["body_bits"] == 8 and r["seed"] == min(d[r["shape"]].keys()):
                pass
        # slope of 8-bit loss ~ log10(d/L), using shape metadata from rows
        meta = {}
        for r in sel_rows(tier, budget, list(seed_mean8)):
            meta[r["shape"]] = r["d_over_L"]
        xs = [math.log10(meta[s]) for s in seed_mean8 if s in meta]
        ys = [seed_mean8[s] for s in seed_mean8 if s in meta]
        if len(xs) >= 2:
            xm, ym = st.mean(xs), st.mean(ys)
            num = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
            den = sum((x - xm) ** 2 for x in xs)
            out["slope_b"] = num / den if den else None
    return out


def bootstrap(tier, budget, shapes, reps=4000, seed=20261212):
    rng = random.Random(seed + tier // 1000000 + int(budget) + len(shapes))
    d = per_shape_seed_means(tier, budget, shapes)
    shapes_ok = [s for s in shapes if s in d]
    data = {}
    for s in shapes_ok:
        seeds = sorted(d[s].keys())
        s8 = [d[s][sd][8] for sd in seeds if 8 in d[s][sd]]
        pairs = [[(d[s][sd][8], d[s][sd][4] - d[s][sd][8])
                  for sd in seeds if 8 in d[s][sd] and 4 in d[s][sd]]]
        # store per-seed pair list
        data[s] = dict(s8=s8, drops=[p[1] for p in pairs[0]],
                       n=len(seeds))
    rs, ess, ebs = [], [], []
    for _ in range(reps):
        drawn = [rng.choice(shapes_ok) for _ in shapes_ok]
        shape_means = []
        drops_all = []
        for s in drawn:
            v = data[s]
            if v["n"] == 0:
                continue
            k = len(v["s8"])
            samp8 = [rng.choice(v["s8"]) for _ in range(k)]
            shape_means.append(st.mean(samp8))
            kd = len(v["drops"])
            if kd:
                drops_all.append(st.mean([rng.choice(v["drops"]) for _ in range(kd)]))
        if len(shape_means) < 2 or not drops_all:
            continue
        es = st.stdev(shape_means)
        eb = st.mean(drops_all)
        ess.append(es); ebs.append(eb)
        if eb > 0:
            rs.append(es / eb)
    def ci(arr):
        a = sorted(arr)
        return [a[int(0.025 * (len(a) - 1))], a[int(0.975 * (len(a) - 1))]]
    return dict(E_S_ci=ci(ess), E_B_ci=ci(ebs), R_ci=ci(rs) if rs else None,
                n_reps=len(rs))


def clean(m):
    if m is None:
        return None
    return {k: (round(v, 6) if isinstance(v, float) else v)
            for k, v in m.items() if k != "seed_mean8"}


result = {}

print("=" * 70)
print("1) Full table per scale/budget (row layout, pre-registered lr per tier)")
print("=" * 70)
allm = []
for tier in sorted(LR):
    budgets = sorted({float(r["budget"]) for r in ROWS
                      if r["tier"] == tier and abs(float(r.get("lr_mult", 1.0)) - LR[tier]) < 1e-9})
    for b in budgets:
        shapes = sorted({r["shape"] for r in sel_rows(tier, b)
                         if r["body_bits"] == 8})
        m = metrics(tier, b, shapes)
        if m:
            rec = dict(tier=tier, budget=b, **clean(m))
            allm.append(rec)
            print(f"{tier/1e6:4.0f}M b{b:5.0f} n={m['n_shapes']} E_S={m['E_S']:.4f} "
                  f"ESps={m['E_S_per_seed']:.4f} E_B={m['E_B']:.4f} R={m['R']:.3f} "
                  f"E3={m['E_3']:.3f} E2={m['E_2']:.3f} slope={m.get('slope_b', float('nan')):+.4f}")
result["all"] = allm

print("\n" + "=" * 70)
print("2) Matched 3-shape ladder at budget 2000 with two-level bootstrap CI")
print("=" * 70)
match = {}
for tier, shapes in LADDER.items():
    m = metrics(tier, 2000.0, shapes)
    bs = bootstrap(tier, 2000.0, shapes)
    rec = dict(tier=tier, budget=2000.0, shapes=shapes, **clean(m), bootstrap=bs)
    match[tier] = rec
    print(f"{tier/1e6:4.0f}M match3 E_S={m['E_S']:.4f} CI={[round(x,4) for x in bs['E_S_ci']]} "
          f"E_B={m['E_B']:.4f} CI={[round(x,4) for x in bs['E_B_ci']]} "
          f"R={m['R']:.3f} CI={[round(x,3) for x in bs['R_ci']]}")
result["matched3_b2000"] = match

print("\n" + "=" * 70)
print("3) Shape ranking at budget 2000 (8-bit seed-mean; plus 4-bit and drops)")
print("=" * 70)
rank = {}
for tier in sorted(LR):
    shapes = sorted({r["shape"] for r in sel_rows(tier, 2000.0) if r["body_bits"] == 8})
    d = per_shape_seed_means(tier, 2000.0, shapes)
    tab = {}
    for s in shapes:
        v8 = [d[s][sd][8] for sd in d[s] if 8 in d[s][sd]]
        v4 = [d[s][sd][4] for sd in d[s] if 4 in d[s][sd]]
        v3 = [d[s][sd][3] for sd in d[s] if 3 in d[s][sd]]
        v2 = [d[s][sd][2] for sd in d[s] if 2 in d[s][sd]]
        if not v8:
            continue
        tab[s] = dict(n=len(v8), L8=st.mean(v8), L4=st.mean(v4) if v4 else None,
                      L3=st.mean(v3) if v3 else None, L2=st.mean(v2) if v2 else None,
                      d4=st.mean([a - b for a, b in zip(v4, v8)]) if v4 else None,
                      d3=st.mean([a - b for a, b in zip(v3, v8)]) if v3 else None,
                      d2=st.mean([a - b for a, b in zip(v2, v8)]) if v2 else None)
    order = sorted(tab, key=lambda s: tab[s]["L8"])
    print(f"\n{tier/1e6:.0f}M 2000 (rank by 8-bit):")
    print("  shape      n   8bit    4bit    Δ8→4    3bit    2bit")
    for s in order:
        t = tab[s]
        print(f"  {s:8s} {t['n']:2d}  {t['L8']:.4f}  {t['L4']:.4f}  {t['d4']:+.4f}  {t['L3']:.3f}  {t['L2']:.3f}")
    rank[tier] = dict(order=order, table=tab)
result["ranking_b2000"] = rank

print("\n" + "=" * 70)
print("4) Sub-shape comparison: 10M@1000 vs 2000 (e10_d09, 3 seeds)")
print("=" * 70)
for b in (1000.0, 2000.0):
    m = metrics(10_000_000, b, ["e10_d09"])
    d = per_shape_seed_means(10_000_000, b, ["e10_d09"])["e10_d09"]
    v8 = st.mean([d[sd][8] for sd in d if 8 in d[sd]])
    v4 = st.mean([d[sd][4] for sd in d if 4 in d[sd]])
    print(f"10M e10_d09 b{b:g}: n_seeds={len(d)} 8bit={v8:.4f} 4bit={v4:.4f} Δ={v4-v8:+.4f}")
result["10M_d09_1000_vs_2000"] = {"1000_8bit": None}
for b in (1000.0, 2000.0):
    d = per_shape_seed_means(10_000_000, b, ["e10_d09"])["e10_d09"]
    if d:
        result["10M_d09_1000_vs_2000"][f"{int(b)}_8bit"] = round(st.mean(d[sd][8] for sd in d if 8 in d[sd]), 4)

print("\n" + "=" * 70)
print("5) 1M@4000 triple (e1_d11,e1_d32,e1_d96) vs same triple at 2000")
print("=" * 70)
for b in (2000.0, 4000.0):
    m = metrics(1_000_000, b, SUB_TRIPLE)
    if m:
        print(f"1M b{b:g} triple: E_S={m['E_S']:.4f} E_B={m['E_B']:.4f} R={m['R']:.3f} "
              f"n={m['n_shapes']} seeds={m['seeds']}")
        result.setdefault("1M_triple_2000_4000", {})[int(b)] = clean(m)

print("\n" + "=" * 70)
print("6) Holdout windows (budget 2000, row) vs primary")
print("=" * 70)
hraw = json.load(open(os.path.join(DATA_DIR, "eval_holdout_all.json"), encoding="utf-8"))
hded = {}
for r in hraw:
    if r.get("layout") != "row":
        continue
    key = (r["tier"], r["shape"], r["seed"], float(r["budget"]),
           r["body_bits"], r.get("layout"), float(r.get("lr_mult", 1.0)))
    hded[key] = r
HROWS = list(hded.values())
def hmetrics(tier, budget, shapes):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in HROWS:
        if r["tier"] == tier and float(r["budget"]) == budget and r["shape"] in shapes:
            if abs(float(r.get("lr_mult", 1.0)) - LR.get(tier, 1.0)) > 1e-9:
                continue
            d[r["shape"]][r["seed"]][r["body_bits"]] = r["val_loss"]
    sm = {}
    for s in shapes:
        v = [d[s][sd][8] for sd in d.get(s, {}) if 8 in d[s][sd]]
        if v: sm[s] = st.mean(v)
    if len(sm) < 2: return None
    es = st.stdev(sm.values())
    drops = []
    for s in sm:
        for sd, bm in d[s].items():
            if 8 in bm and 4 in bm:
                drops.append(bm[4] - bm[8])
    eb = st.mean(drops) if drops else None
    return dict(E_S=es, E_B=eb, R=es/eb if eb else None, n=len(sm),
                L8={k: round(v, 4) for k, v in sm.items()})
result["holdout"] = {}
for tier, shapes in LADDER.items():
    m = hmetrics(tier, 2000.0, shapes)
    if m:
        print(f"{tier/1e6:4.0f}M holdout match3: n={m['n']} E_S={m['E_S']:.4f} E_B={m['E_B']:.4f} R={m['R']:.3f} L8={m['L8']}")
        result["holdout"][str(tier)] = m
    else:
        print(f"{tier/1e6:4.0f}M holdout: incomplete rows")

print("\n" + "=" * 70)
print("7) Subword contrast (BPE vocab 1024, 1M shapes, 2B subword tokens)")
print("=" * 70)
sub_root = os.path.join(OLD, "results_subword")
sub = collections.defaultdict(lambda: collections.defaultdict(dict))
sub_names = sorted(os.listdir(sub_root)) if os.path.isdir(sub_root) else []
for run in sub_names:
    rdir = os.path.join(sub_root, run)
    if not os.path.isdir(rdir): continue
    shape = run.split("_sub_")[0]
    # load 8bit fp16 from quant json; fp16_val_loss stored per json
    vals = {}
    fp16 = None
    for f in glob.glob(os.path.join(rdir, "quant_b*_e*_g*_row.json")):
        j = json.load(open(f, encoding="utf-8"))
        b = j["body_bits"]
        vals[b] = j["val_loss"]
        fp16 = j.get("fp16_val_loss")
    sub[shape][run] = dict(vals=vals, fp16=fp16)
print("runs:", {s: sorted(sub[s]) for s in sub})
sw = {}
for s in sorted(sub):
    runs = sub[s]
    l8 = [r["vals"][8] for r in runs.values()]
    l4 = [r["vals"][4] for r in runs.values()]
    l3 = [r["vals"][3] for r in runs.values()]
    l2 = [r["vals"][2] for r in runs.values()]
    sw[s] = dict(n=len(l8), L8=st.mean(l8), L4=st.mean(l4), L3=st.mean(l3), L2=st.mean(l2),
                 d4=st.mean([a - b for a, b in zip(l4, l8)]),
                 d3=st.mean([a - b for a, b in zip(l3, l8)]),
                 d2=st.mean([a - b for a, b in zip(l2, l8)]))
    print(f"{s}: n={len(l8)} fp16={st.mean([r['fp16'] for r in runs.values() if r['fp16'] is not None]):.4f} "
          f"8bit={sw[s]['L8']:.4f} 4bit={sw[s]['L4']:.4f} d4={sw[s]['d4']:+.4f} d3={sw[s]['d3']:+.4f}")
# E_S across 3 shapes (seed-mean), E_B across all shape-seed points
if len(sw) >= 2:
    es = st.stdev([sw[s]["L8"] for s in sw])
    eb = st.mean([sw[s]["d4"] for s in sw])
    print(f"subword 3-shape E_S={es:.4f} E_B={eb:.4f} R={es/eb:.3f}")
    result["subword"] = dict(per_shape=sw, E_S=es, E_B=eb, R=es/eb)
# byte-level triple comparison at 1M b2000
m = metrics(1_000_000, 2000.0, SUB_TRIPLE)
if m:
    print(f"byte-level same triple (b2000): E_S={m['E_S']:.4f} E_B={m['E_B']:.4f} R={m['R']:.3f}")

print("\n" + "=" * 70)
print("8) Fixed 2000-step arm (10M, 5 shapes x 3 seeds, train 2000 steps)")
print("=" * 70)
fx_root = os.path.join(OLD, "results_fixed2000")
fx = collections.defaultdict(lambda: collections.defaultdict(dict))
fx_names = sorted(os.listdir(fx_root)) if os.path.isdir(fx_root) else []
for dname in fx_names:
    dd = os.path.join(fx_root, dname)
    if not os.path.isdir(dd): continue
    shape, seed = dname.rsplit("_s", 1)
    for f in glob.glob(os.path.join(dd, "quant_b*_e*_g128.json")):
        j = json.load(open(f, encoding="utf-8"))
        fx[shape][seed][j["body_bits"]] = j["val_loss"]
fx_tab = {}
for s in sorted(fx):
    v8 = [fx[s][sd][8] for sd in fx[s] if 8 in fx[s][sd]]
    v4 = [fx[s][sd][4] for sd in fx[s] if 4 in fx[s][sd]]
    fx_tab[s] = dict(n=len(v8), L8=st.mean(v8), L4=st.mean(v4) if v4 else None,
                     d4=st.mean([a - b for a, b in zip(v4, v8)]) if v4 else None)
    print(f"{s}: n={len(v8)} 8bit={fx_tab[s]['L8']:.4f} 4bit={fx_tab[s]['L4']:.4f} d4={fx_tab[s]['d4']:+.4f}")
if len(fx_tab) >= 2:
    es = st.stdev([fx_tab[s]["L8"] for s in fx_tab])
    eb = st.mean([fx_tab[s]["d4"] for s in fx_tab])
    order = sorted(fx_tab, key=lambda s: fx_tab[s]["L8"])
    print(f"fixed2000: order={order} E_S={es:.4f} E_B={eb:.4f} R={es/eb:.3f}")
    result["fixed2000"] = dict(per_shape=fx_tab, order=order, E_S=es, E_B=eb, R=es/eb)

print("\n" + "=" * 70)
print("9) 3M residual_scaled & muP controls (8-bit row)")
print("=" * 70)
res = {}
for f in glob.glob(os.path.join(OLD, "results_residual", "*", "quant_b8_e8_g128.json")):
    j = json.load(open(f, encoding="utf-8"))
    name = os.path.basename(os.path.dirname(f))
    shape = name.split("_b")[0]
    res[name] = j["val_loss"]
    base = [r for r in sel_rows(3_000_000, 2000.0, [shape])
            if r["seed"] == 1234 and r["body_bits"] == 8]
    b8 = base[0]["val_loss"] if base else None
    print(f"{name}: rsFalse={j['val_loss']:.4f} grid_base={b8:.4f} delta={j['val_loss']-b8:+.4f}")
result["residual_rsFalse"] = res
mup = {}
for f in glob.glob(os.path.join(OLD, "results_mup", "*", "quant_b8_e8_g128.json")):
    j = json.load(open(f, encoding="utf-8"))
    name = os.path.basename(os.path.dirname(f))
    mup[name] = j["val_loss"]
    budget = float(name.split("_b")[1].split("_")[0])
    base = [r for r in sel_rows(3_000_000, budget, ["e3_d32"])
            if r["seed"] == 1234 and r["body_bits"] == 8]
    b8 = base[0]["val_loss"] if base else None
    print(f"{name}: muP={j['val_loss']:.4f} grid_base={b8:.4f} delta={j['val_loss']-b8:+.4f}")
result["muP"] = mup

print("\n" + "=" * 70)
print("10) 10M run-level convergence check (training val_loss curve, last 20%)")
print("=" * 70)
conv = {}
for box, base in [("OLD", OLD), ("NEW", NEW)]:
    for mp in sorted(glob.glob(os.path.join(base, "runs_en", "e10_*_b2000_lr0.125_s*", "metrics.jsonl"))):
        run = os.path.basename(os.path.dirname(mp))
        vals = []
        for line in open(mp, encoding="utf-8"):
            try:
                j = json.loads(line)
            except Exception:
                continue
            if "val_loss" in j:
                vals.append((j["step"], j["val_loss"]))
        if not vals:
            continue
        total = 2441406
        tail = [v for s, v in vals if s >= 0.8 * total]
        d = None
        if len(tail) >= 2:
            d = tail[-1] - tail[0]
        conv[run] = dict(n_eval=len(vals), last=vals[-1][1],
                         tail_n=len(tail), tail_delta=d)
        print(f"{run}: evals={len(vals)} last={vals[-1][1]:.4f} "
              f"last20%_delta={d if d is None else round(d, 4)}")
result["convergence"] = conv

json.dump(result, open(os.path.join(HERE, "analysis_results.json"), "w"),
          ensure_ascii=False, indent=1)
print("\nwrote analysis_results.json")
