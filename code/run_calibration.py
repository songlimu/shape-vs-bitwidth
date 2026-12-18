"""Short calibration runs used to fit each shape's loss curve.

Equal-predicted-residual training needs L(t) = E + B*t^-beta for every shape
before the final token budgets can be chosen. This trains each shape for a short
budget with denser validation (steps // 30) so the power-law fit has enough
points.

Output: runs_cal/<shape>_s<seed>/
"""
import argparse
import json
import os
import subprocess
import sys
import time

from main_shapes import SHAPES, to_model_config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_v21_4k")
RUNS = os.path.join(BASE, "runs_cal")
LOGS = os.path.join(BASE, "logs")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "calibration.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiers", nargs="*", type=float, default=[6, 12, 24, 48, 100])
    p.add_argument("--shapes", nargs="*", default=None, help="optional shape-name filter")
    p.add_argument("--tokens", type=float, default=1e8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--no-residual-scaled", action="store_true")
    args = p.parse_args()

    wanted = {int(t * 1e6) for t in args.tiers}
    selected = [s for s in SHAPES if s["tier"] in wanted]
    if args.shapes:
        selected = [s for s in selected if s["name"] in args.shapes]
    for s in selected:
        out = os.path.join(RUNS, f"{s['name']}_s{args.seed}")
        if os.path.exists(os.path.join(out, "summary.json")):
            log(f"skip {s['name']}: done")
            continue
        os.makedirs(out, exist_ok=True)
        cfg = to_model_config(s)
        if args.no_residual_scaled:
            cfg.residual_scaled = False
        cfg_path = os.path.join(out, "model_config.json")
        json.dump(cfg.to_dict(), open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

        tokens = int(args.tokens)
        per_step = s["batch"] * 512 * s["grad_accum"]
        steps = max(200, tokens // per_step)
        cmd = [
            sys.executable, "train.py",
            "--data-dir", DATA,
            "--out", out,
            "--config", cfg_path,
            "--tokens", str(tokens),
            "--batch", str(s["batch"]),
            "--seq", "512",
            "--grad-accum", str(s["grad_accum"]),
            "--lr", "3e-4",
            "--lr-scale", "sqrt",
            "--eval-every", str(max(100, steps // 30)),
            "--log-every", "50",
            "--seed", str(args.seed),
        ]
        if os.path.exists(os.path.join(out, "ckpt.pt")):
            cmd += ["--resume", os.path.join(out, "ckpt.pt")]
        log(f"RUN {s['name']} tokens={tokens} steps={steps} eval_every={max(100, steps//30)}")
        subprocess.run(cmd, cwd=SRC, check=True)
    log(f"done: {len(selected)} shapes")


if __name__ == "__main__":
    main()
