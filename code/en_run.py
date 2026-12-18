"""Coordinate training runs for the English TinyStories grid.

Grid: 3 tiers x 5 shapes x per-tier budgets x seeds. Each run is named
<shape>_b<budget>_s<seed>, where budget is tokens per parameter, so several
budgets of the same shape coexist.

Usage:
    python src/en_run.py --tiers 1 3 --budgets 5 20 80 320 --seeds 1234 1235 1236
    python src/en_run.py --shapes e1_d32 --budgets 20 --seeds 1234

Runs that already have summary.json are skipped; runs with ckpt.pt resume.
"""
import argparse
import json
import os
import subprocess
import sys
import time

from en_shapes import SHAPES, BATCH, SEQ, GRAD_ACCUM, to_model_config, shape_params

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_en")
RUNS = os.path.join(BASE, "runs_en")
LOGS = os.path.join(BASE, "logs")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "en_grid.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiers", nargs="*", type=float, default=[1, 3, 10])
    p.add_argument("--shapes", nargs="*", default=None)
    p.add_argument("--budgets", nargs="*", type=float, default=[20, 80, 320, 1000, 2000])
    p.add_argument("--seeds", nargs="*", type=int, default=[1234, 1235, 1236])
    p.add_argument("--data", default="data_fineweb",
                   help="data dir name under BASE (data_en=TinyStories, data_fineweb=FineWeb-Edu)")
    p.add_argument("--lr-mult", nargs="*", type=float, default=[1.0],
                   help="learning-rate multipliers relative to 3e-4*sqrt(512/d)")
    p.add_argument("--cuda-graph", action="store_true",
                   help="pass --cuda-graph to train.py (same math, fewer launches)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    DATA = os.path.join(BASE, args.data)

    tiers = {int(t * 1e6) for t in args.tiers}
    selected = [s for s in SHAPES if s["tier"] in tiers]
    if args.shapes:
        selected = [s for s in selected if s["name"] in args.shapes]

    for s in selected:
        cfg = to_model_config(s)
        base_lr = 6e-4 * (512.0 / cfg.d_model) ** 0.5  # 2x anchor: 2000 档顶点（原 3e-4）
        per_step = BATCH * SEQ * GRAD_ACCUM
        for budget in args.budgets:
            tokens = int(s["tier"] * budget)
            steps = max(200, tokens // per_step)
            for mult in args.lr_mult:
                lr = base_lr * mult
                tag = "" if mult == 1.0 else f"_lr{mult:g}"
                for seed in args.seeds:
                    run = f"{s['name']}_b{budget:g}{tag}_s{seed}"
                    out = os.path.join(RUNS, run)
                    if os.path.exists(os.path.join(out, "summary.json")):
                        continue
                    if args.dry_run:
                        log(f"DRY {run} tokens={tokens} steps={steps} lr={lr:.3e}")
                        continue
                    os.makedirs(out, exist_ok=True)
                    cfg_path = os.path.join(out, "model_config.json")
                    json.dump(cfg.to_dict(), open(cfg_path, "w", encoding="utf-8"),
                              ensure_ascii=False, indent=2)
                    cmd = [
                        sys.executable, "train.py", "--data-dir", DATA, "--out", out,
                        "--config", cfg_path, "--tokens", str(tokens),
                        "--batch", str(BATCH), "--seq", str(SEQ),
                        "--grad-accum", str(GRAD_ACCUM),
                        "--lr", f"{lr:.6e}", "--lr-scale", "none",
                        "--eval-every", str(max(200, steps // 40)),
                        "--log-every", "50", "--seed", str(seed),
                    ]
                    if args.cuda_graph:
                        cmd.append("--cuda-graph")
                    ckpt = os.path.join(out, "ckpt.pt")
                    if os.path.exists(ckpt):
                        cmd += ["--resume", ckpt]
                    log(f"RUN {run} params={shape_params(s)/1e6:.2f}M tokens={tokens} "
                        f"steps={steps} lr={lr:.3e}")
                    subprocess.run(cmd, cwd=SRC, check=True)
    log("done")


if __name__ == "__main__":
    main()
