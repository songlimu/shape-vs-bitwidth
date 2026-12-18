# -*- coding: utf-8 -*-
"""Merge the section files into one manuscript with figure/table numbering (论文全文_v2.md)."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "分节源文件")
OUT = os.path.join(ROOT, "论文全文_v2.md")


def read(name):
    with open(os.path.join(SRC, name), encoding="utf-8-sig") as f:
        return f.read()


def split_sections(md):
    parts = re.split(r"(?m)^(?=# )", md)
    out = []
    for p in parts:
        if p.startswith("# "):
            out.append((p.splitlines()[0][2:].strip(), p.rstrip() + "\n"))
    return out


def once(s, old, new):
    if old not in s:
        raise SystemExit("anchor not found: " + repr(old[:70]))
    return s.replace(old, new, 1)


FIG1 = ("!FIG figures/fig1_R_vs_scale.png | Figure 1. Ratio of shape effect to bit-width effect at "
        "2000 bytes/parameter. (a) pre-specified ladder with shape-set sensitivity intervals; "
        "(b) full 5-shape grid; (c) span-free auxiliary b/E_B.")
FIG2 = ("!FIG figures/fig2_effects_vs_budget.png | Figure 2. Effect sizes vs training budget "
        "(row quantisation; ladder = pre-specified 3 shapes per tier).")
FIG4 = ("!FIG figures/fig4_pareto_frontier.png | Figure 4. Size-loss Pareto frontier at 2000 "
        "bytes/parameter (row quantisation, 3-seed means).")

TITLES = [
    ("# 4. Results: does the shape / bit-width trade-off move with scale or budget?",
     "# 4. Results: Does the Shape / Bit-Width Trade-Off Move with Scale or Budget?"),
    ("## 3.1. Data and tokenisation", "## 3.1. Data and Tokenisation"),
    ("## 3.3. Shape grid", "## 3.3. Shape Grid"),
    ("## 3.4. Training budgets", "## 3.4. Training Budgets"),
    ("## 3.5. Optimisation and learning rate", "## 3.5. Optimisation and Learning Rate"),
    ("## 3.6. Quantisation and stored size", "## 3.6. Quantisation and Stored Size"),
    ("## 3.8. Metrics and statistics", "## 3.8. Metrics and Statistics"),
    ("## 3.9. Selection analysis", "## 3.9. Selection Analysis"),
    ("## 4.1. The ratio at the 2000 bytes/parameter anchor", "## 4.1. The Ratio at the 2000 Bytes/Parameter Anchor"),
    ("## 4.2. Shape ordering at the anchor", "## 4.2. Shape Ordering at the Anchor"),
    ("## 4.3. Effects across the budget axis", "## 4.3. Effects across the Budget Axis"),
    ("## 4.4. Robustness of the anchor and of the evaluation", "## 4.4. Robustness of the Anchor and of the Evaluation"),
    ("## 4.5. Controls and undertrained arms", "## 4.5. Controls and Undertrained Arms"),
    ("# 5. Selection under a storage budget", "# 5. Selection under a Storage Budget"),
    ("# Appendix A. Per-run evaluation records", "# Appendix A. Per-Run Evaluation Records"),
    ("# Appendix B. Learning-rate calibration", "# Appendix B. Learning-Rate Calibration"),
    ("# Appendix C. Sensitivity tables and controls", "# Appendix C. Sensitivity Tables and Controls"),
]


def main():
    front = dict(split_sections(read("04_摘要_引言_相关工作_结论_v2_en.md")))
    method = read("01_方法章_v2_en.md")
    results = read("02_结果章_v2_en.md")

    i, j = method.find("Status:"), method.find("## 3.1 Data and tokenisation")
    method = method[:i].rstrip() + "\n\n" + method[j:]
    method = once(method, "# 3 Method (v2, updated 2026-12-18)", "# 3 Method")
    method = once(method, "| Tier | Shape | L | d | f | d/L | f/d | Params |",
                  "**Table 1.** Shape grid: parameter-matched shapes per tier (head dimension 32, "
                  "one key-value head, tied embeddings).\n\n| Tier | Shape | L | d | f | d/L | f/d | Params |")
    method = once(method, "| Tier | Budgets (bytes/param) | Shapes per budget | Bytes at the largest budget | Fraction of the 20B corpus |",
                  "**Table 2.** Training budgets and shape coverage.\n\n"
                  "| Tier | Budgets (bytes/param) | Shapes per budget | Bytes at the largest budget | Fraction of the 20B corpus |")

    results = once(results,
                   "Figures refer to `figures/` of this folder\n(fig1 = R vs scale, fig2 = effects vs budget, fig3 = ranking, fig4 = Pareto frontier).",
                   "Figures 1-3 and Tables 1-8 are referenced below; Table A10 and Figure A1 are printed "
                   "in Appendix C, and the PNG files are in `figures/`.")
    results = once(results, "At 2000 bytes/parameter the pre-specified ratio on the matched ladder is",
                   "At 2000 bytes/parameter the pre-specified ratio on the matched ladder is "
                   "(Table 3, Figure 1a):")
    results = once(results, "| Tier | E_S | E_B (8->4) | R_match3 | re-sampling interval | E_S_deb | R_deb |",
                   "**Table 3.** Pre-specified ratio at 2000 bytes/parameter (matched 3-shape ladder, "
                   "row quantisation, 3 seeds).\n\n"
                   "| Tier | E_S | E_B (8->4) | R_match3 | re-sampling interval | E_S_deb | R_deb |")
    results = once(results, "| Tier | R_full5 | b (ladder) | b/E_B (ladder) | b (full 5) | b/E_B (full 5) |",
                   "**Table 4.** Auxiliary readings at 2000 bytes/parameter: full-grid ratio, slope b "
                   "and b/E_B.\n\n"
                   "| Tier | R_full5 | b (ladder) | b/E_B (ladder) | b (full 5) | b/E_B (full 5) |")
    results = once(results, "## 4.2 Shape ordering at the anchor",
                   FIG1 + "\n\n## 4.2 Shape ordering at the anchor")
    results = once(results,
                   "## 4.2 Shape ordering at the anchor\n\n| Rank | 1M (8-bit) | 3M (8-bit) | 10M (8-bit) |",
                   "## 4.2 Shape ordering at the anchor\n\n"
                   "**Table 5.** Shape ordering at 2000 bytes/parameter (8-bit validation loss, "
                   "seed means).\n\n"
                   "| Rank | 1M (8-bit) | 3M (8-bit) | 10M (8-bit) |")
    hdr = "| bytes/param | 20 | 80 | 320 | 1000 | 2000 |"
    results = once(results,
                   "1M, pre-specified ladder (3 shapes, same value at 2000 as 0.01258 in Section 4.1):\n\n" + hdr,
                   "1M, pre-specified ladder (3 shapes, same value at 2000 as 0.01258 in Section "
                   "4.1) (Table 7):\n\n**Table 7.** 1M tier across budgets, pre-specified ladder.\n\n" + hdr)
    results = once(results, "3M, ladder; 10M, ladder:\n\n" + hdr,
                   "3M, ladder; 10M, ladder (Table 8):\n\n"
                   "**Table 8.** 3M and 10M tiers across budgets, ladder.\n\n" + hdr)
    results = once(results, "## 4.5 Controls and undertrained arms",
                   FIG2 + "\n\n## 4.5 Controls and undertrained arms")
    results = once(results,
                   "bytes/parameter (row quantisation, 3-seed means).\n\nBetween 0.5 MB",
                   "bytes/parameter (row quantisation, 3-seed means).\n\n" + FIG4 + "\n\nBetween 0.5 MB")
    results = once(results,
                   "| Budget (MB) | Best admissible | Loss | H8 regret | H4 regret |",
                   "**Table 9.** Selection at sample storage budgets (2000 bytes/parameter).\n\n"
                   "| Budget (MB) | Best admissible | Loss | H8 regret | H4 regret |")

    # moved floats: Table 6 -> Table A10, Figure 3 -> Figure A1; renumber main tables 7,8,9 -> 6,7,8;
    # and Figure 4 -> Figure 3 so that main figures stay 1-3
    results = results.replace("Table 6", "Table A10").replace("Figure 3", "Figure A1")
    results = (results.replace("Table 7", "Table 6").replace("Table 8", "Table 7")
               .replace("Table 9", "Table 8"))
    results = results.replace("Figure 4", "Figure 3")

    chunks = [front[t] for t in ["Abstract", "1 Introduction", "2 Related Work"]]
    chunks.append(method.strip() + "\n")
    chunks.append(results.strip() + "\n")
    for t in ["6 Discussion", "7 Limitations", "8 Conclusion", "Author Contributions", "Funding",
              "Institutional Review Board Statement", "Informed Consent Statement",
              "Data Availability Statement", "Conflicts of Interest", "Supplementary Materials",
              "References"]:
        chunks.append(front[t])
    for title, text in split_sections(read("07_Appendix_v2_en.md")):
        chunks.append(text)

    head = ("# Bit width dominates shape in small language models: a controlled study from 1M to 10M "
            "parameters and 20 to 4000 bytes per parameter\n\n"
            "Shuang Song *\n\n"
            "College of Artificial Intelligence, Dalian Maritime University, Dalian 116026, China\n\n"
            "*Correspondence: song1210@dlmu.edu.cn; ORCID: https://orcid.org/0009-0000-7212-2419*\n\n")
    md = head + "\n".join(chunks)
    # MDPI style: abstract as a labelled paragraph, section numbers with a dot
    md = re.sub(r"(?ms)^# Abstract\n\n(.*?)\n\n\*\*Keywords:\*\*",
                lambda m: "**Abstract:** " + " ".join(m.group(1).split()) + "\n\n**Keywords:**", md)
    md = re.sub(r"(?m)^# (\d) ", r"# \1. ", md)
    md = re.sub(r"(?m)^## (\d\.\d) ", r"## \1. ", md)
    for a, b in TITLES:
        md = md.replace(a, b, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(md)
    print("written", OUT, "chars", len(md), "figures", md.count("!FIG "))
    print("sections:", re.findall(r"(?m)^# (.+)$", md))


if __name__ == "__main__":
    main()
