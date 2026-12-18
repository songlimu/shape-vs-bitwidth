"""Pick the 10M learning-rate multiplier from the calibration eval results.

Preregistered rule (docs_v2/规模轴执行方案.md):
  1. take the lowest 8-bit val loss (eval_en protocol, 2000 windows, row layout)
  2. if the spread is < 0.01, use 0.5 (the 3M anchor), no interpolation
  3. if the lowest point is an endpoint (0.25 or 2.0), add one outer point
     (0.125 or 4.0) instead of extrapolating

Modes:
  default        print LR_TABLE rows and LR_CHOOSE / LR_NEED_EXTRA
  --check-only   verify the four calibration runs finished (exit 1 if not)
  --eval-missing run the missing 8-bit evaluations with quantize.py
"""
import argparse
import json
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs_en")
RES = os.path.join(BASE, "results_calib")
SHAPE, BUDGET, SEED = "e10_d09", 2000, 1234
BASE_MULTS = [0.25, 0.5, 1.0, 2.0]
EXTRA_MULTS = [0.125, 4.0]
NOISE = 0.01


def tag(m):
    return "" if m == 1.0 else f"_lr{m:g}"


def run_name(m):
    return f"{SHAPE}_b{BUDGET:g}{tag(m)}_s{SEED}"


def quant_path(m):
    return os.path.join(RES, run_name(m), "quant_b8_e8_g128.json")


def check(m):
    """Return (ok, why). Verifies summary.json and ckpt step alignment."""
    r = os.path.join(RUNS, run_name(m))
    sp = os.path.join(r, "summary.json")
    cp = os.path.join(r, "ckpt.pt")
    if not os.path.exists(sp):
        return False, "no summary.json"
    if not os.path.exists(cp):
        return False, "no ckpt.pt"
    try:
        import torch
        expected = json.load(open(sp))["steps"]
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        if ck.get("step") != expected:
            return False, f"ckpt step {ck.get('step')} != summary {expected}"
    except Exception as e:
        return False, f"ckpt check failed: {type(e).__name__}"
    return True, ""


def loss_of(m):
    try:
        return float(json.load(open(quant_path(m)))["val_loss"])
    except Exception:
        return None


def eval_one(m):
    out = os.path.join(RES, run_name(m))
    cmd = [sys.executable, "quantize.py",
           "--ckpt", os.path.join(RUNS, run_name(m), "ckpt.pt"),
           "--data-dir", os.path.join(BASE, "data_fineweb"), "--out", out,
           "--body-bits", "8", "--embed-bits", "8", "--group-size", "128",
           "--layout", "row", "--eval-mode", "subset", "--eval-iters", "2000"]
    print(f"[eval] lr-mult={m:g}", flush=True)
    return subprocess.run(cmd, cwd=os.path.join(BASE, "src")).returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--eval-missing", action="store_true")
    args = p.parse_args()

    mults = list(BASE_MULTS)
    for m in EXTRA_MULTS:
        if os.path.exists(quant_path(m)) or os.path.exists(
                os.path.join(RUNS, run_name(m), "ckpt.pt")):
            if m not in mults:
                mults.append(m)

    missing = []
    for m in mults:
        ok, why = check(m)
        if not ok:
            missing.append((m, why))

    if args.check_only:
        for m, why in missing:
            print(f"LR_MISSING {m:g} {why}")
        if missing:
            print("LR_CHECK_FAIL")
            return 1
        print("LR_CHECK_OK")
        return 0

    if args.eval_missing:
        rc = 0
        for m in mults:
            if not check(m)[0]:
                continue
            if loss_of(m) is None:
                rc |= eval_one(m)
        return 0 if rc == 0 else 1

    if missing:
        for m, why in missing:
            print(f"LR_MISSING {m:g} {why}")
        print("LR_FAIL incomplete calibration runs")
        return 1

    rows = []
    for m in mults:
        l = loss_of(m)
        if l is None:
            print(f"LR_MISSING {m:g} no quant_b8 json")
            continue
        print(f"LR_TABLE {m:g} {l:.6f}")
        rows.append((m, l))
    if not rows:
        print("LR_FAIL no usable calibration points")
        return 1

    best_m, best_l = min(rows, key=lambda r: r[1])
    spread = max(l for _, l in rows) - min(l for _, l in rows)
    print(f"LR_SPREAD {spread:.6f} best={best_m:g} {best_l:.6f}")
    if spread < NOISE:
        print("LR_CHOOSE 0.5")
        print("LR_REASON spread<0.01 -> 3M anchor, no interpolation")
        return 0
    have_extra = any(m in EXTRA_MULTS for m in mults)
    if best_m in (0.25, 2.0) and not have_extra:
        need = 0.125 if best_m == 0.25 else 4.0
        print(f"LR_NEED_EXTRA {need:g}")
        return 0
    print(f"LR_CHOOSE {best_m:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
