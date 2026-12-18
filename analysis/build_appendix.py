# -*- coding: utf-8 -*-
"""Build appendices: per-run CSV, sensitivity/controls tables, appendix Word file."""
import collections
import csv
import itertools
import json
import math
import os
import statistics as st

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.shared import Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PACK = r"D:\claude_shujv\小模型形状量化\论文材料_20261218"
raw = json.load(open(os.path.join(PACK, "01_合并评测数据", "eval_summary_all.json"), encoding="utf-8"))
hold = json.load(open(os.path.join(PACK, "01_合并评测数据", "eval_holdout_all.json"), encoding="utf-8"))
res = json.load(open(os.path.join(PACK, "03_分析结果", "analysis_results.json"), encoding="utf-8"))
LR = {1_000_000: 1.0, 3_000_000: 0.5, 10_000_000: 0.125}
LAD = {1_000_000: ["e1_d11", "e1_d32", "e1_d53"],
       3_000_000: ["e3_d09", "e3_d32", "e3_d45"],
       10_000_000: ["e10_d09", "e10_d32", "e10_d59"]}
TL = {1_000_000: "1M", 3_000_000: "3M", 10_000_000: "10M"}

# ---------------------------------------------------------------- Appendix A CSV
rows = sorted(raw, key=lambda r: (r["tier"], float(r["budget"]), r["shape"], r["seed"],
                                  r.get("layout", ""), r["body_bits"]))
csv_path = os.path.join(ROOT, "附录A_逐run结果.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["tier", "shape", "budget_bytes_per_param", "seed", "layout", "body_bits",
                "embed_bits", "group_size", "lr_mult", "val_loss", "val_ppl", "size_mb",
                "fp16_val_loss", "delta_vs_fp16", "params", "n_layers", "d_model", "ffn_dim",
                "d_over_L", "mlp_ratio"])
    for r in rows:
        w.writerow([r["tier"], r["shape"], r["budget"], r["seed"], r.get("layout"),
                    r["body_bits"], r.get("embed_bits"), r.get("group_size"),
                    r.get("lr_mult"), f"{r['val_loss']:.6f}", f"{r['val_ppl']:.4f}",
                    r.get("size_mb"), f"{r.get('fp16_val_loss', float('nan')):.6f}",
                    f"{r['val_loss'] - r.get('fp16_val_loss', 0):.6f}", r.get("params"),
                    r.get("n_layers"), r.get("d_model"), r.get("ffn_dim"),
                    round(r.get("d_over_L", 0), 2), round(r.get("mlp_ratio", 0), 2)])
print("csv rows:", len(rows), "->", csv_path)


def est(tier, budget, shapes=None, layout="row"):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in raw:
        if r.get("layout") != layout or r["tier"] != tier or float(r["budget"]) != float(budget):
            continue
        if abs(float(r.get("lr_mult", 1.0)) - LR[tier]) > 1e-9:
            continue
        if shapes and r["shape"] not in shapes:
            continue
        d[r["shape"]][r["seed"]][r["body_bits"]] = r["val_loss"]
    sm = {s: st.mean(v[sd][8] for sd in v if 8 in v[sd]) for s, v in d.items() if any(8 in v[sd] for sd in v)}
    if len(sm) < 2:
        return None
    disp = st.variance(list(sm.values()))
    vs = [st.variance([v[sd][8] for sd in v]) for v in d.values() if sum(1 for sd in v if 8 in v[sd]) > 1]
    es = math.sqrt(disp)
    es_deb = math.sqrt(max(0.0, disp - (st.mean(vs) / 3.0 if vs else 0.0)))
    drops = [v[sd][4] - v[sd][8] for v in d.values() for sd in v if 8 in v[sd] and 4 in v[sd]]
    eb = st.mean(drops)
    return dict(E_S=es, E_S_deb=es_deb, E_B=eb, R=es / eb, R_deb=es_deb / eb, L8=sm)


# ---------------------------------------------------------------- docx helpers
doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Pt(36)
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(9)


def P(text, size=9, bold=False, italic=False, mono=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.font.name = "Consolas" if mono else "Times New Roman"
    rPr = r._element.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = rPr.makeelement(qn("w:rFonts"), {})
        rPr.append(rf)
    rf.set(qn("w:eastAsia"), "宋体")
    p.paragraph_format.space_after = Pt(1)
    return p


def T(rows, header=True, size=8.0):
    from docx.table import _Cell
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=0, cols=ncol)
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        r = t.add_row()
        for j, tc in enumerate(r._tr.tc_lst):
            c = _Cell(tc, t)
            run = c.paragraphs[0].add_run(str(row[j]) if j < len(row) else "")
            run.font.size = Pt(size)
            run.bold = bool(header and i == 0)
    doc.add_paragraph()


P("Appendix (v2) - 2026-12-18 material pack", 14, bold=True)
P("A: per-run evaluation records (row and flat layouts); B: learning-rate calibration; "
  "C: sensitivity tables and controls.", 9, italic=True)

# ---------------------------------------------------------------- Appendix A docx table
P("Appendix A. Per-run evaluation records (row layout, 696 cells; the full file with flat "
  "layout and all fields is 附录A_逐run结果.csv)", 11, bold=True)
P("Columns: tier, shape, bytes/param, seed, bits, val_loss (nats/byte), ppl, size_mb. "
  "Three seeds per cell; 8/4/3/2 bits; row-grouped quantisation.")
hdr = ["Tier", "Shape", "b/p", "Seed", "bits", "val_loss", "ppl", "size_MB"]
tbl = [hdr]
for r in rows:
    if r.get("layout") != "row":
        continue
    tbl.append([TL[r["tier"]], r["shape"], f"{float(r['budget']):g}", r["seed"],
                r["body_bits"], f"{r['val_loss']:.4f}", f"{r['val_ppl']:.3f}", f"{r['size_mb']:.3f}"])
T(tbl, size=6.5)
print("appendix A table rows:", len(tbl) - 1)
doc.save(os.path.join(ROOT, "附录_v2.docx"))
print("saved part1")

# ---------------------------------------------------------------- Appendix B: LR calibration
P("Appendix B. Learning-rate calibration", 11, bold=True)
P("Peak rate rule: lr_peak = m_t * 6e-4 * sqrt(512/d); multipliers m_t = 1.0 (1M), 0.5 (3M), "
  "0.125 (10M). All decisions use the 2000-batch re-evaluation, never the 20-window "
  "training-time curve.")
P("B.1  10M, e10_d09, 2000 bytes/parameter, seed 1234: five-point sweep (8-bit validation loss):",
  9.5, bold=True)
cal_root = os.path.join(PACK, "02_实验结果", "旧机", "results_calib")
cals = []
for name in sorted(os.listdir(cal_root)):
    fp = os.path.join(cal_root, name, "quant_b8_e8_g128.json")
    if os.path.exists(fp):
        j = json.load(open(fp, encoding="utf-8"))
        tag = name.replace("e10_d09_b2000_", "")
        mult = 1.0 if not tag.startswith("lr") else float(tag[2:].split("s1234")[0].rstrip("_"))
        cals.append((mult, j["val_loss"]))
bt = [["multiplier", "8-bit val loss"]]
for mult, loss in sorted(cals):
    bt.append([f"{mult:g}", f"{loss:.4f}"])
T(bt)
P("Selected: 0.125 (lowest point, at the edge of the sweep).", 8.5, italic=True)
P("B.2  3M: paired re-evaluation at 2000 bytes/parameter, multipliers 0.5 vs 1.0, three shapes "
  "(e3_d09, e3_d32, e3_d45): 0.5 is lower by 0.0050-0.0087 nats on every shape (paired SE "
  "0.00013-0.00015); mean difference 0.0074 (shape-level SE 0.0012). Selected: 0.5. "
  "(Run records for the 1.0 side are not part of this pack; the comparison is documented in "
  "docs_v2/规模轴执行方案.md.)", 8.5)
P("B.3  1M: 2x/1x sweep over all five shapes at 2000 bytes/parameter: four of five shapes "
  "optimal at the 6e-4 form (multiplier 1.0); e1_d26 prefers the 1x rate by 0.010 nats. "
  "Because e1_d26 and e1_d32 share d = 128 but differ in L and f, the deviation is not "
  "attributed to depth or width separately. (Documented in docs_v2/英文实验设计.md.)", 8.5)
P("B.4  10M 1000-vs-2000 check on the calibrated shape e10_d09: 8-bit loss 0.8992 at 1000 and "
  "0.8894 at 2000; 4-bit drop 0.1319 and 0.1309.", 8.5)
doc.add_page_break()

# ---------------------------------------------------------------- Appendix C: sensitivity
P("Appendix C. Sensitivity tables and controls", 11, bold=True)
P("C.1  Primary vs debiased standard deviation (matched 3-shape ladder, 2000 bytes/parameter, "
  "row layout, 3 seeds)", 9.5, bold=True)
ct = [["Tier", "E_S pre-reg", "R pre-reg", "E_S debiased", "R debiased", "E_B", "re-sampling interval"]]
for t in (1_000_000, 3_000_000, 10_000_000):
    m = est(t, 2000.0, LAD[t])
    ci = res["matched3_b2000"][str(t)]["bootstrap"]["R_ci"]
    ct.append([TL[t], f"{m['E_S']:.5f}", f"{m['R']:.4f}", f"{m['E_S_deb']:.5f}",
               f"{m['R_deb']:.4f}", f"{m['E_B']:.4f}", f"[{ci[0]:.3f}, {ci[1]:.3f}]"])
T(ct)
P("Interval = two-level re-sampling interval (seed level n=3, shape level over 3 fixed design "
  "points, 4000 reps, seed 20261212); not a 95% confidence interval. Three of the 10 shape "
  "combinations are degenerate (E_S = 0, R = 0).", 8.5, italic=True)

P("C.2  The 10 shape-set combinations of the ladder (R, ascending; dagger = degenerate)", 9.5, bold=True)
ct = [["Tier", "10 combinations of R (ascending)"]]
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
        es = st.stdev([sm[s] for s in combo])
        e = st.mean([eb[s] for s in combo])
        vals.append(es / e if e > 0 else 0.0)
    vals = sorted(vals)
    txtv = ", ".join(("0\u2020" if v == 0 else f"{v:.3f}") for v in vals)
    ct.append([TL[t], txtv])
T(ct)

P("C.3  Quantisation grouping layout (matched ladder, 2000 bytes/parameter)", 9.5, bold=True)
ct = [["Tier", "layout", "E_S", "E_B", "R"]]
for t in (1_000_000, 3_000_000, 10_000_000):
    for lay in ("row", "flat"):
        m = est(t, 2000.0, LAD[t], layout=lay)
        ct.append([TL[t], lay] + ([f"{m['E_S']:.4f}", f"{m['E_B']:.4f}", f"{m['R']:.3f}"] if m else ["-", "-", "-"]))
T(ct)
P("flat: 128-weight groups over the flattened matrix (groups span output rows); row: groups "
  "along the input dimension within each output row. 3M flat runs are not in this pack.",
  8.5, italic=True)

P("C.4  Independent re-evaluation (second set of 2000 batches, seed 20261231)", 9.5, bold=True)
ht = [["Tier", "E_S", "E_B", "R", "L8 (seed means)"]]
for t in (1_000_000, 3_000_000, 10_000_000):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in hold:
        if r["tier"] == t and float(r["budget"]) == 2000.0 and r["shape"] in LAD[t]:
            d[r["shape"]][r["seed"]][r["body_bits"]] = r["val_loss"]
    sm = {s: st.mean(v[sd][8] for sd in v) for s, v in d.items()}
    drops = [v[sd][4] - v[sd][8] for v in d.values() for sd in v if 8 in v[sd] and 4 in v[sd]]
    es, eb = st.stdev(sm.values()), st.mean(drops)
    ht.append([TL[t], f"{es:.4f}", f"{eb:.4f}", f"{es / eb:.3f}",
               ", ".join(f"{s}={sm[s]:.4f}" for s in LAD[t])])
T(ht)
doc.save(os.path.join(ROOT, "附录_v2.docx"))
print("saved part2")

P("C.5  Subword control (BPE vocab 1024, 2B subword tokens, 1M shapes)", 9.5, bold=True)
sw = res["subword"]["per_shape"]
ct = [["Shape", "seeds", "parameters", "embed share", "8-bit", "4-bit", "drop 8->4"]]
meta = {"e1_d11": (1072992, "9.2%"), "e1_d32": (1097856, "11.9%"), "e1_d96": (1147200, "17.1%")}
for s in ("e1_d11", "e1_d32", "e1_d96"):
    v = sw[s]
    ct.append([s, int(v["n"]), f"{meta[s][0]:,}", meta[s][1], f"{v['L8']:.4f}", f"{v['L4']:.4f}",
               f"{v['d4']:+.4f}"])
ct.append(["E_S / E_B", "", "", "", f"{res['subword']['E_S']:.4f}", f"{res['subword']['E_B']:.4f}",
           f"R = {res['subword']['R']:.3f}"])
T(ct)
P("Loss units are nats per subword token and are not comparable with byte-level losses; the "
  "three shapes are not parameter-identical (embedding share grows with width).", 8.5, italic=True)

P("C.6  Undertrained arm: fixed 2000 steps at 10M (5 shapes x 3 seeds)", 9.5, bold=True)
fx = res["fixed2000"]
ct = [["Shape", "seeds", "8-bit", "4-bit", "drop 8->4"]]
for s in sorted(fx["per_shape"], key=lambda x: fx["per_shape"][x]["L8"]):
    v = fx["per_shape"][s]
    ct.append([s, int(v["n"]), f"{v['L8']:.4f}", f"{v['L4']:.4f}", f"{v['d4']:+.4f}"])
ct.append(["E_S / E_B / R", "", f"{fx['E_S']:.4f}", f"{fx['E_B']:.4f}", f"R = {fx['R']:.3f}"])
T(ct)
P("2000 steps = 16.4 MB = 1.6 bytes/parameter at 10M.", 8.5, italic=True)

P("C.7  Controls at 3M (single seed, 1234)", 9.5, bold=True)
ct = [["Run", "8-bit loss", "grid baseline", "difference"],
      ["e3_d09 b2000 residual_scaled=False", "0.9804", "1.0008", "-0.0205"],
      ["e3_d96 b2000 residual_scaled=False", "1.0328", "1.0309", "+0.0019"],
      ["e3_d32 b2000 muP init", "1.0156", "1.0148", "+0.0008"],
      ["e3_d32 b20 muP init", "1.2463", "1.2381", "+0.0082"]]
T(ct)

P("C.8  Convergence check, 10M runs at 2000 bytes/parameter (training-time 20-window eval, "
  "SE about 0.023)", 9.5, bold=True)
conv = res.get("convergence", {})
ct = [["run", "evals", "last val_loss", "change over last 20% of steps"]]
for run in sorted(conv):
    v = conv[run]
    d = v.get("tail_delta")
    ct.append([run, v.get("n_eval"), f"{v['last']:.4f}",
               "-" if d is None else f"{d:+.4f}"])
T(ct)
P("The change is within the noise of the 20-window evaluation; it shows no systematic "
  "deterioration and does not establish convergence.", 8.5, italic=True)

# ---------------------------------------------------------------- C.9 moved from main text
from docx.shared import Cm

P("C.9  Items moved from the main text: Table 6 and Figure 3", 9.5, bold=True)
t6path = os.path.join(ROOT, "分节源文件", "_table6_block.md")
if os.path.exists(t6path):
    with open(t6path, encoding="utf-8-sig") as f6:
        lines6 = [x for x in f6.read().splitlines() if x.strip()]
    cap6 = [x for x in lines6 if not x.startswith("|")][0].replace("**", "")
    P(cap6, 9)
    rows6 = [[c.strip() for c in x.strip().strip("|").split("|")] for x in lines6 if x.startswith("|")]
    T(rows6)
fig3 = os.path.join(ROOT, "figures", "fig3_shape_ranking_2000.png")
if os.path.exists(fig3):
    doc.add_picture(fig3, width=Cm(15.5))
    P("Figure 3. Shape ordering at 2000 bytes/parameter (3-seed means; error bars = 1 s.d. across seeds).",
      8.5, italic=True)

# full Pareto frontier list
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
pts9 = sorted((size9[k], st.mean(v), k) for k, v in tab9.items())
front9, best9 = [], 1e9
for sz, loss, k in pts9:
    if loss < best9 - 1e-12:
        front9.append((sz, loss, k))
        best9 = loss
P("Complete Pareto frontier at 2000 bytes/parameter (row quantisation, 3-seed means; "
  "moved from Section 5):", 9, bold=True)
for sz, loss, k in front9:
    P(f"{sz:7.3f} MB   {TL[k[0]]:>3} {k[2]}-bit {k[1]:8s}  {loss:.4f}", 8.5, mono=True)

doc.save(os.path.join(ROOT, "附录_v2.docx"))
print("saved", os.path.join(ROOT, "附录_v2.docx"))
