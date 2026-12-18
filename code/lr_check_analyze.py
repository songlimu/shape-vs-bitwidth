"""Paired LR comparison from an eval_en summary (same 2000 windows).

For each shape, diff = L(lr=1.0) - L(lr=0.5) per window; positive means 0.5
is better. SE is the paired-window SE, so it is much smaller than the
train-time eval noise.
"""
import argparse
import json
import os
import statistics as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("--eval", default=os.path.join(BASE, "results_lr_check", "eval_summary.json"))
p.add_argument("--bits", type=int, default=8)
args = p.parse_args()

rows = json.load(open(args.eval, encoding="utf-8"))
shapes = sorted({r["shape"] for r in rows})
print(f"{'shape':8s} {'n_win':>6s} {'L(0.5)':>9s} {'L(1.0)':>9s} {'diff':>9s} {'SE':>7s} {'z':>6s}")
diffs = []
for shape in shapes:
    a = [r for r in rows if r["shape"] == shape and r["seed"] == 1234
         and r["budget"] == 2000 and r["body_bits"] == args.bits and r.get("lr_mult") == 0.5]
    b = [r for r in rows if r["shape"] == shape and r["seed"] == 1234
         and r["budget"] == 2000 and r["body_bits"] == args.bits and r.get("lr_mult") == 1.0]
    if not a or not b:
        print(f"{shape}: missing rows")
        continue
    wa, wb = a[0]["window_losses"], b[0]["window_losses"]
    n = min(len(wa), len(wb))
    d = [wb[i] - wa[i] for i in range(n)]
    m, sd = st.mean(d), st.stdev(d)
    se = sd / n ** 0.5
    diffs.append((m, se))
    print(f"{shape:8s} {n:>6d} {a[0]['val_loss']:>9.6f} {b[0]['val_loss']:>9.6f} "
          f"{m:>+9.6f} {se:>7.6f} {m/se:>6.2f}")

if diffs:
    mm = st.mean(x[0] for x in diffs)
    # shape-level SE is conservative; report both
    se_shape = st.stdev([x[0] for x in diffs]) / len(diffs) ** 0.5 if len(diffs) > 1 else float("nan")
    print(f"\nmean diff across shapes {mm:+.6f}  (shape-level SE {se_shape:.6f})")
    print("positive = lr 0.5 better")
