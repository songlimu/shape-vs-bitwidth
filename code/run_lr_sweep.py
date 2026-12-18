"""Learning-rate sweep for the 30M shapes.

The main grid uses one rule, peak_lr = 3e-4 * sqrt(512 / d_model), which only
accounts for width. Deeper models are known to prefer lower learning rates, and
the rule hands the narrowest (deepest) shape the largest value. This script
reruns the 30M shapes at 0.5x and 2x their rule-derived peak, everything else
identical, so the effect of the learning rate can be separated from the shape.

Residual scaling is a flag so the sweep can be run under whichever residual
configuration the diagnostic runs select.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

from main_shapes import SHAPES, shape_params, shape_tokens, to_model_config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_v21_4k")
RUNS = os.path.join(BASE, "runs_main")
LOGS = os.path.join(BASE, "logs")

BASE_LR = 3e-4


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "lr_sweep.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=["p30_deep", "p30_mid", "p30_wide"])
    p.add_argument("--mults", nargs="*", type=float, default=[0.5, 2.0])
    p.add_argument("--tokens", type=float, default=None, help="override tokens per run")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--no-residual-scaled", action="store_true")
    args = p.parse_args()

    selected = [s for s in SHAPES if s["name"] in args.shapes]
    if not selected:
        raise SystemExit("no shapes selected")

    tag = "_res" if args.residual_scaled else ""
    for s in selected:
        for mult in args.mults:
            name = f"{s['name']}_lr{mult:g}{tag}_s{args.seed}"
            out = os.path.join(RUNS, name)
            if os.path.exists(os.path.join(out, "summary.json")):
                log(f"skip {name}: summary exists")
                continue
            os.makedirs(out, exist_ok=True)

            cfg = to_model_config(s)
            if args.no_residual_scaled:
                cfg.residual_scaled = False
            cfg_path = os.path.join(out, "model_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)

            peak = BASE_LR * math.sqrt(512.0 / cfg.d_model) * mult
            tokens = int(args.tokens) if args.tokens else shape_tokens(s)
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
                "--lr", str(peak),
                "--lr-scale", "none",
                "--eval-every", str(eval_every),
                "--log-every", "50",
                "--seed", str(args.seed),
            ]
            if os.path.exists(os.path.join(out, "ckpt.pt")):
                cmd += ["--resume", os.path.join(out, "ckpt.pt")]

            log(f"RUN {name} lr={peak:.3e} ({mult}x of rule) steps={steps} "
                f"residual_scaled={cfg.residual_scaled}")
            subprocess.run(cmd, cwd=SRC, check=True)

    log(f"done: {len(selected)} shapes x {len(args.mults)} mults")


if __name__ == "__main__":
    main()
