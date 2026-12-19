# -*- coding: utf-8 -*-
"""Reproduce Table A14: four-seed robustness check on the 1M matched ladder.

Reads the public per-run tables in data/:
  AppendixA_per_run_records.csv   (seeds 1234-1236, 1,116 records)
  AppendixA_seed1237_records.csv  (seed 1237, 36 records)
For the 1M ladder shapes e1_d11, e1_d32 and e1_d53 at 80, 320 and 2000
bytes/parameter, prints E_S, E_B and R = E_S / E_B for the pre-specified
three-seed sample and for the sample with the fourth seed added.
E_S = std(ddof=1) of the per-shape seed-mean 8-bit row loss;
E_B = mean over shape-seed pairs of (4-bit loss - 8-bit loss).
"""
import csv
import io
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
SHAPES = ["e1_d11", "e1_d32", "e1_d53"]
BUDGETS = ["80.0", "320.0", "2000.0"]


def load(name, encoding):
    with io.open(os.path.join(DATA, name), encoding=encoding) as f:
        return list(csv.DictReader(f))


main = [r for r in load("AppendixA_per_run_records.csv", "utf-8-sig")
        if r["layout"] == "row" and r["shape"] in SHAPES
        and r["budget_bytes_per_param"] in BUDGETS
        and r["lr_mult"] == "1.0"]
extra = [r for r in load("AppendixA_seed1237_records.csv", "utf-8")
         if r["layout"] == "row" and r["shape"] in SHAPES
         and r["budget_bytes_per_param"] in BUDGETS and r["lr_mult"] == "1.0"]
print("main rows", len(main), "+ seed-1237 rows", len(extra))


def stats(rows, budget, seeds):
    sub = [r for r in rows if r["budget_bytes_per_param"] == budget
           and r["seed"] in seeds]
    loss = {(r["shape"], r["seed"], r["body_bits"]): float(r["val_loss"])
            for r in sub}
    mean8 = [st.mean(loss[(s, sd, "8")] for sd in seeds) for s in SHAPES]
    es = st.stdev(mean8)
    drops = [loss[(s, sd, "4")] - loss[(s, sd, "8")]
             for s in SHAPES for sd in seeds]
    eb = st.mean(drops)
    return es, eb, es / eb


print("%10s  %12s  %12s  %8s  %12s  %12s  %8s"
      % ("bytes/param", "E_S (3 seeds)", "E_B (3 seeds)", "R (3 seeds)",
         "E_S (4 seeds)", "E_B (4 seeds)", "R (4 seeds)"))
for b in BUDGETS:
    e3 = stats(main, b, ("1234", "1235", "1236"))
    e4 = stats(main + extra, b, ("1234", "1235", "1236", "1237"))
    print("%10.0f  %12.4f  %12.4f  %8.3f  %12.4f  %12.4f  %8.3f"
          % (float(b), e3[0], e3[1], e3[2], e4[0], e4[1], e4[2]))
