"""Train the nine main-experiment shapes on the new corpus.

Each tier trains three shapes at 10 tokens per parameter. The 100M shapes use
batch 8 with gradient accumulation 2 to fit the 8 GB card; every shape still
sees 8192 tokens per optimizer step.

Run names are <shape>_s<seed>, so several seeds can coexist.
"""
import argparse
import json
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
PY = sys.executable


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "grid.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_dir(shape, seed):
    return os.path.join(RUNS, f"{shape['name']}_s{seed}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=None, help="shape names, default all")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tokens-mult", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    selected = [s for s in SHAPES if not args.shapes or s["name"] in args.shapes]
    if not selected:
        raise SystemExit("no shapes selected")

    for s in selected:
        out = run_dir(s, args.seed)
        summary = os.path.join(out, "summary.json")
        ckpt = os.path.join(out, "ckpt.pt")
        if os.path.exists(summary):
            log(f"skip {s['name']} s{args.seed}: summary exists")
            continue
        os.makedirs(out, exist_ok=True)

        cfg = to_model_config(s)
        cfg_path = os.path.join(out, "model_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)

        tokens = shape_tokens(s, args.tokens_mult)
        per_step = s["batch"] * 512 * s["grad_accum"]
        steps = tokens // per_step
        eval_every = max(500, steps // 50)
        cmd = [
            PY, "train.py",
            "--data-dir", DATA,
            "--out", out,
            "--config", cfg_path,
            "--tokens", str(tokens),
            "--batch", str(s["batch"]),
            "--seq", "512",
            "--grad-accum", str(s["grad_accum"]),
            "--lr", "3e-4",
            "--lr-scale", "sqrt",
            "--eval-every", str(eval_every),
            "--log-every", "50",
            "--seed", str(args.seed),
        ]
        if os.path.exists(ckpt):
            cmd += ["--resume", ckpt]

        log(
            f"RUN {s['name']} s{args.seed} params={shape_params(s)/1e6:.2f}M "
            f"tokens={tokens/1e6:.1f}M steps={steps} eval_every={eval_every}"
        )
        log("CMD " + " ".join(cmd))
        if args.dry_run:
            continue
        subprocess.run(cmd, cwd=SRC, check=True)

    log(f"done: {len(selected)} shapes")


if __name__ == "__main__":
    main()
