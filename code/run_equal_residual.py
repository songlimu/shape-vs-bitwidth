"""Equal-predicted-residual training driver.

Two modes:

  budget  Fit L(t) = E + B * t^-beta on each run's validation curve, then solve
          T = (B / R*)^(1/beta) so every shape stops the same predicted distance
          from its own asymptote. Writes budgets.json.

  train   Read budgets.json and train each entry for exactly that many tokens
          with the given learning rate, writing to runs_main/<shape>_er_s<seed>.

The point: the main grid trains every shape for 10 tokens/parameter, which left
deep further from convergence than wide (residual 0.62 vs 0.44 at 30M). Equal
residuals remove training sufficiency as a confounder for the shape comparison.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from main_shapes import SHAPES, shape_params, to_model_config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_v21_4k")
RUNS = os.path.join(BASE, "runs_main")
LOGS = os.path.join(BASE, "logs")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "equal_residual.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_curve(run_dir):
    path = os.path.join(run_dir, "metrics.jsonl")
    t, y = [], []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "val_loss" in r:
            t.append(r["step"] * 8192)
            y.append(r["val_loss"])
    return np.array(t, float), np.array(y, float)


def fit_power_law(t, y):
    best = None
    for beta in np.arange(0.05, 0.60, 0.005):
        x = t ** (-beta)
        A = np.vstack([np.ones_like(x), x]).T
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        sse = ((y - A @ coef) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, beta, coef[0], coef[1])
    sse, beta, E, B = best
    r2 = 1 - sse / ((y - y.mean()) ** 2).sum()
    return {"E": float(E), "beta": float(beta), "B": float(B), "r2": float(r2)}


def mode_budget(args):
    out = {}
    for spec in args.runs:
        name, run = spec.split("=")
        run_dir = os.path.join(args.runs_dir, run)
        t, y = load_curve(run_dir)
        fit = fit_power_law(t, y)
        residual_now = fit["B"] * t.max() ** (-fit["beta"])
        tokens = (fit["B"] / args.residual) ** (1.0 / fit["beta"])
        out[name] = {
            "source_run": run,
            "fit": fit,
            "residual_at_end": residual_now,
            "tokens_target": float(tokens),
            "tokens_target_b": float(tokens / 1e9),
            "over_corpus": bool(tokens > args.corpus_tokens),
        }
        log(
            f"{name:<10} E={fit['E']:.3f} beta={fit['beta']:.3f} r2={fit['r2']:.4f} "
            f"residual_now={residual_now:.3f} -> target tokens={tokens/1e9:.2f}B "
            f"{'(OVER CORPUS)' if tokens > args.corpus_tokens else ''}"
        )
    path = os.path.join(BASE, "runs_main", "equal_residual_budgets.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    log(f"budgets written to {path}")


def mode_train(args):
    path = os.path.join(BASE, "runs_main", "equal_residual_budgets.json")
    budgets = json.load(open(path, encoding="utf-8"))
    by_name = {s["name"]: s for s in SHAPES}
    entry_lr = json.load(open(args.lr_json, encoding="utf-8")) if args.lr_json else {}

    for name, b in budgets.items():
        if name not in by_name:
            log(f"skip {name}: not in shape table")
            continue
        s = by_name[name]
        tokens = int(b["tokens_target"])
        if tokens > args.corpus_tokens:
            log(f"skip {name}: {tokens/1e9:.2f}B exceeds corpus")
            continue
        lr = entry_lr.get(name)
        if lr is None:
            log(f"skip {name}: no learning rate in {args.lr_json}")
            continue
        for seed in args.seeds:
            run = f"{name}_er_s{seed}"
            out = os.path.join(RUNS, run)
            if os.path.exists(os.path.join(out, "summary.json")):
                log(f"skip {run}: summary exists")
                continue
            os.makedirs(out, exist_ok=True)
            cfg = to_model_config(s)
            if args.no_residual_scaled:
                cfg.residual_scaled = False
            cfg_path = os.path.join(out, "model_config.json")
            json.dump(cfg.to_dict(), open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

            per_step = s["batch"] * 512 * s["grad_accum"]
            steps = tokens // per_step
            eval_every = max(500, steps // 50)
            cmd = [
                sys.executable, "train.py",
                "--data-dir", DATA,
                "--out", out,
                "--config", cfg_path,
                "--tokens", str(tokens),
                "--batch", str(s["batch"]),
                "--seq", "512",
                "--grad-accum", str(s["grad_accum"]),
                "--lr", str(lr),
                "--lr-scale", "none",
                "--eval-every", str(eval_every),
                "--log-every", "50",
                "--seed", str(seed),
            ]
            if os.path.exists(os.path.join(out, "ckpt.pt")):
                cmd += ["--resume", os.path.join(out, "ckpt.pt")]
            log(f"RUN {run} tokens={tokens} steps={steps} lr={lr:.3e} "
                f"residual_scaled={cfg.residual_scaled}")
            subprocess.run(cmd, cwd=SRC, check=True)
    log("done")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)

    pb = sub.add_parser("budget")
    pb.add_argument("--runs", nargs="+", required=True, help="name=run_dir pairs")
    pb.add_argument("--residual", type=float, default=0.6, help="target residual in nats (delta)")
    pb.add_argument("--runs-dir", default=RUNS, help="directory holding the calibration runs")
    pb.add_argument("--corpus-tokens", type=float, default=1.6e9)

    pt = sub.add_parser("train")
    pt.add_argument("--lr-json", default=None, help="JSON mapping shape -> learning rate")
    pt.add_argument("--seeds", nargs="*", type=int, default=[1234, 1235])
    pt.add_argument("--no-residual-scaled", action="store_true")
    pt.add_argument("--corpus-tokens", type=float, default=1.6e9)

    args = p.parse_args()
    if args.mode == "budget":
        mode_budget(args)
    else:
        mode_train(args)


if __name__ == "__main__":
    main()
