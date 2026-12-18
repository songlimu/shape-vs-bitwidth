# -*- coding: utf-8 -*-
"""Generate the appendix as Markdown (07_Appendix_v2_en.md) to merge into the manuscript."""
import collections
import itertools
import json
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "分节源文件")
PACK = r"D:\claude_shujv\小模型形状量化\论文材料_20261218"
raw = json.load(open(os.path.join(PACK, "01_合并评测数据", "eval_summary_all.json"), encoding="utf-8"))
hold = json.load(open(os.path.join(PACK, "01_合并评测数据", "eval_holdout_all.json"), encoding="utf-8"))
res = json.load(open(os.path.join(PACK, "03_分析结果", "analysis_results.json"), encoding="utf-8"))
LR = {1_000_000: 1.0, 3_000_000: 0.5, 10_000_000: 0.125}
LAD = {1_000_000: ["e1_d11", "e1_d32", "e1_d53"],
       3_000_000: ["e3_d09", "e3_d32", "e3_d45"],
       10_000_000: ["e10_d09", "e10_d32", "e10_d59"]}
TL = {1_000_000: "1M", 3_000_000: "3M", 10_000_000: "10M"}


def md_table(rows):
    out_t = ["| " + " | ".join(str(c) for c in rows[0]) + " |",
             "|" + "|".join("---" for _ in rows[0]) + "|"]
    for r in rows[1:]:
        out_t.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out_t)


def est(t, budget, shapes=None, layout="row"):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in raw:
        if r.get("layout") != layout or r["tier"] != t or float(r["budget"]) != float(budget):
            continue
        if abs(float(r.get("lr_mult", 1.0)) - LR[t]) > 1e-9:
            continue
        if shapes and r["shape"] not in shapes:
            continue
        d[r["shape"]][r["seed"]][r["body_bits"]] = r["val_loss"]
    sm = {s: st.mean(v[sd][8] for sd in v if 8 in v[sd]) for s, v in d.items()
          if any(8 in v[sd] for sd in v)}
    if len(sm) < 2:
        return None
    disp = st.variance(list(sm.values()))
    vs = [st.variance([v[sd][8] for sd in v if 8 in v[sd]]) for v in d.values()
          if sum(1 for sd in v if 8 in v[sd]) > 1]
    es = math.sqrt(disp)
    deb = math.sqrt(max(0.0, disp - (st.mean(vs) / 3 if vs else 0.0)))
    drops = [v[sd][4] - v[sd][8] for v in d.values() for sd in v if 8 in v[sd] and 4 in v[sd]]
    eb = st.mean(drops)
    return dict(E_S=es, E_S_deb=deb, E_B=eb, R=es / eb, R_deb=deb / eb)


OUT = []


def main():
    OUT.append("# Appendix A. Per-run evaluation records\n")
    OUT.append("The complete per-run table is provided as Supplementary Material (`附录A_逐run结果.csv`, "
               "1,116 rows and 20 columns, covering the 696 row-layout records and the 420 flat-layout "
               "records). The tables below report the aggregated quantities used in the paper.\n")
    OUT.append("# Appendix B. Learning-rate calibration\n")
    OUT.append("Peak rate rule: lr_peak = m_t * 6e-4 * sqrt(512/d), with m_t = 1.0 (1M), 0.5 (3M) and "
               "0.125 (10M). All decisions use the 2000-batch re-evaluation, not the 20-window "
               "training-time curve. Table A1 lists the five-point sweep on the 10M calibration shape; "
               "B.2-B.4 summarise the 3M and 1M checks.\n")
    cal_root = os.path.join(PACK, "02_实验结果", "旧机", "results_calib")
    cals = []
    for name in sorted(os.listdir(cal_root)):
        fp = os.path.join(cal_root, name, "quant_b8_e8_g128.json")
        if os.path.exists(fp):
            j = json.load(open(fp, encoding="utf-8"))
            tag = name.replace("e10_d09_b2000_", "")
            mult = 1.0 if not tag.startswith("lr") else float(tag[2:].split("s1234")[0].rstrip("_"))
            cals.append((mult, j["val_loss"]))
    rows = [["multiplier", "8-bit val loss"]] + [[f"{m:g}", f"{l:.4f}"] for m, l in sorted(cals)]
    OUT.append("**Table A1.** 10M, e10_d09, 2000 bytes/parameter, seed 1234: five-point learning-rate "
               "sweep (8-bit validation loss).\n")
    OUT.append(md_table(rows) + "\n")
    OUT.append("Selected: 0.125 (lowest point, at the edge of the sweep).\n")
    OUT.append("B.2  3M: paired re-evaluation at 2000 bytes/parameter, multipliers 0.5 vs 1.0, three "
               "shapes (e3_d09, e3_d32, e3_d45): 0.5 is lower by 0.0050-0.0087 nats on every shape "
               "(paired SE 0.00013-0.00015), mean difference 0.0074 (shape-level SE 0.0012). "
               "Selected: 0.5.\n")
    OUT.append("B.3  1M: 2x/1x sweep over all five shapes at 2000 bytes/parameter: four of five "
               "shapes optimal at the 6e-4 form; e1_d26 prefers the 1x rate by 0.010 nats. Because "
               "e1_d26 and e1_d32 share d = 128 but differ in L and f, the deviation is not attributed "
               "to depth or width separately.\n")
    OUT.append("B.4  10M 1000-vs-2000 check on e10_d09: 8-bit loss 0.8992 at 1000 and 0.8894 at 2000; "
               "4-bit drop 0.1319 and 0.1309.\n")

    OUT.append("# Appendix C. Sensitivity tables and controls\n\nTables A2-A9 report the sensitivity and control quantities quoted in Section 4; Table A10 and Figure A1 are the two items moved from the main text.\n")
    rows = [["Tier", "E_S pre-specified", "R pre-specified", "E_S debiased", "R debiased", "E_B",
             "re-sampling interval"]]
    for t in (1_000_000, 3_000_000, 10_000_000):
        m = est(t, 2000.0, LAD[t])
        ci = res["matched3_b2000"][str(t)]["bootstrap"]["R_ci"]
        rows.append([TL[t], f"{m['E_S']:.5f}", f"{m['R']:.4f}", f"{m['E_S_deb']:.5f}",
                     f"{m['R_deb']:.4f}", f"{m['E_B']:.4f}", f"[{ci[0]:.3f}, {ci[1]:.3f}]"])
    OUT.append("**Table A2.** Primary vs debiased standard deviation (matched 3-shape ladder, 2000 "
               "bytes/parameter, row layout, 3 seeds). The interval is a shape-set sensitivity "
               "interval, not a 95% confidence interval; three of its ten combinations are "
               "degenerate.\n")
    OUT.append(md_table(rows) + "\n")

    rows = [["Tier", "10 combinations of R (ascending; dagger = degenerate)"]]
    for t in (1_000_000, 3_000_000, 10_000_000):
        d = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in raw:
            if r.get("layout") == "row" and r["tier"] == t and float(r["budget"]) == 2000.0 \
                    and r["shape"] in LAD[t] and abs(float(r.get("lr_mult", 1.0)) - LR[t]) < 1e-9:
                d[r["shape"]][r["seed"]][r["body_bits"]] = r["val_loss"]
        sm = {s: st.mean(v[sd][8] for sd in v) for s, v in d.items()}
        eb = {s: st.mean(v[sd][4] - v[sd][8] for sd in v) for s, v in d.items()}
        vals = []
        for combo in itertools.combinations_with_replacement(LAD[t], 3):
            e = st.mean([eb[s] for s in combo])
            vals.append(st.stdev([sm[s] for s in combo]) / e if e > 0 else 0.0)
        rows.append([TL[t], ", ".join(("0\u2020" if x == 0 else f"{x:.3f}") for x in sorted(vals))])
    OUT.append("**Table A3.** The 10 shape-set combinations of the ladder.\n")
    OUT.append(md_table(rows) + "\n")

    rows = [["Tier", "layout", "E_S", "E_B", "R"]]
    for t in (1_000_000, 3_000_000, 10_000_000):
        for lay in ("row", "flat"):
            m = est(t, 2000.0, LAD[t], layout=lay)
            rows.append([TL[t], lay] + ([f"{m['E_S']:.4f}", f"{m['E_B']:.4f}", f"{m['R']:.3f}"] if m
                                        else ["-", "-", "-"]))
    OUT.append("**Table A4.** Quantisation grouping layout (matched ladder, 2000 bytes/parameter). "
               "flat: groups over the flattened matrix; row: groups along the input dimension within "
               "each output row. 3M flat runs are not in this pack.\n")
    OUT.append(md_table(rows) + "\n")

    rows = [["Tier", "E_S", "E_B", "R", "L8 (seed means)"]]
    for t in (1_000_000, 3_000_000, 10_000_000):
        d = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in hold:
            if r["tier"] == t and float(r["budget"]) == 2000.0 and r["shape"] in LAD[t]:
                d[r["shape"]][r["seed"]][r["body_bits"]] = r["val_loss"]
        sm = {s: st.mean(v[sd][8] for sd in v) for s, v in d.items()}
        drops = [v[sd][4] - v[sd][8] for v in d.values() for sd in v if 8 in v[sd] and 4 in v[sd]]
        es, eb = st.stdev(sm.values()), st.mean(drops)
        rows.append([TL[t], f"{es:.4f}", f"{eb:.4f}", f"{es / eb:.3f}",
                     ", ".join(f"{s}={sm[s]:.4f}" for s in LAD[t])])
    OUT.append("**Table A5.** Independent re-evaluation on the second set of 2000 batches "
               "(seed 20261231).\n")
    OUT.append(md_table(rows) + "\n")

    sw = res["subword"]["per_shape"]
    meta = {"e1_d11": (1072992, "9.2%"), "e1_d32": (1097856, "11.9%"), "e1_d96": (1147200, "17.1%")}
    rows = [["Shape", "seeds", "parameters", "embed share", "8-bit", "4-bit", "drop 8->4"]]
    for s in ("e1_d11", "e1_d32", "e1_d96"):
        v = sw[s]
        rows.append([s, int(v["n"]), f"{meta[s][0]:,}", meta[s][1], f"{v['L8']:.4f}", f"{v['L4']:.4f}",
                     f"{v['d4']:+.4f}"])
    rows.append(["E_S / E_B / R", "", "", "", f"{res['subword']['E_S']:.4f}",
                 f"{res['subword']['E_B']:.4f}", f"{res['subword']['R']:.3f}"])
    OUT.append("**Table A6.** Subword control (BPE vocabulary 1024, 2B subword tokens, 1M shapes). "
               "Loss units are nats per subword token and are not comparable with byte-level "
               "losses.\n")
    OUT.append(md_table(rows) + "\n")

    fx = res["fixed2000"]
    rows = [["Shape", "seeds", "8-bit", "4-bit", "drop 8->4"]]
    for s in sorted(fx["per_shape"], key=lambda x: fx["per_shape"][x]["L8"]):
        v = fx["per_shape"][s]
        rows.append([s, int(v["n"]), f"{v['L8']:.4f}", f"{v['L4']:.4f}", f"{v['d4']:+.4f}"])
    rows.append(["E_S / E_B / R", "", f"{fx['E_S']:.4f}", f"{fx['E_B']:.4f}", f"{fx['R']:.3f}"])
    OUT.append("**Table A7.** Undertrained arm: fixed 2000 steps at 10M (5 shapes x 3 seeds; "
               "16.4 MB = 1.6 bytes/parameter).\n")
    OUT.append(md_table(rows) + "\n")

    rows = [["Run", "8-bit loss", "grid baseline", "difference"],
            ["e3_d09 b2000 residual_scaled=False", "0.9804", "1.0008", "-0.0205"],
            ["e3_d96 b2000 residual_scaled=False", "1.0328", "1.0309", "+0.0019"],
            ["e3_d32 b2000 muP init", "1.0156", "1.0148", "+0.0008"],
            ["e3_d32 b20 muP init", "1.2463", "1.2381", "+0.0082"]]
    OUT.append("**Table A8.** Controls at 3M (single seed, 1234).\n")
    OUT.append(md_table(rows) + "\n")

    conv = res.get("convergence", {})
    rows = [["run", "evals", "last val_loss", "change over last 20% of steps"]]
    for run in sorted(conv):
        v = conv[run]
        d = v.get("tail_delta")
        rows.append([run, v.get("n_eval"), f"{v['last']:.4f}", "-" if d is None else f"{d:+.4f}"])
    OUT.append("**Table A9.** Convergence check, 10M runs at 2000 bytes/parameter (training-time "
               "20-window evaluation, SE about 0.023); the change shows no systematic deterioration "
               "and does not establish convergence.\n")
    OUT.append(md_table(rows) + "\n")

    t6path = os.path.join(SRC, "_table6_block.md")
    with open(t6path, encoding="utf-8-sig") as f6:
        lines6 = [x for x in f6.read().splitlines() if x.strip()]
    rows6 = [[c.strip() for c in x.strip().strip("|").split("|")] for x in lines6 if x.startswith("|")]
    OUT.append("**Table A10.** 1M tier across budgets, full 5-shape grid (moved from Section 4.3).\n")
    OUT.append(md_table(rows6) + "\n")
    OUT.append("!FIG figures/fig3_shape_ranking_2000.png | Figure A1. Shape ordering at 2000 "
               "bytes/parameter (3-seed means; error bars = 1 s.d. across seeds).\n")

    tab9 = collections.defaultdict(list)
    size9 = {}
    for r in raw:
        if r.get("layout") != "row" or float(r["budget"]) != 2000.0:
            continue
        if abs(float(r.get("lr_mult", 1.0)) - LR[r["tier"]]) > 1e-9:
            continue
        k = (r["tier"], r["shape"], r["body_bits"])
        tab9[k].append(r["val_loss"])
        size9[k] = r["size_mb"]
    pts = sorted((size9[k], st.mean(v), k) for k, v in tab9.items())
    front, best = [], 1e9
    for sz, loss, k in pts:
        if loss < best - 1e-12:
            front.append((sz, loss, k))
            best = loss
    OUT.append("Complete Pareto frontier at 2000 bytes/parameter (row quantisation, 3-seed means):\n")
    for sz, loss, k in front:
        OUT.append(f"    {sz:7.3f} MB   {TL[k[0]]:>3} {k[2]}-bit {k[1]:8s}  {loss:.4f}")
    OUT.append("")
    with open(os.path.join(SRC, "07_Appendix_v2_en.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))
    print("written 07_Appendix_v2_en.md", len("\n".join(OUT)))


if __name__ == "__main__":
    main()
