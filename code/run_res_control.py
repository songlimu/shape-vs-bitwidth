"""Train the same shapes with depth-aware residual scaling switched on.

The main grid runs with residual_scaled=False. DeepNet-style scaling of the
residual branch by 1/sqrt(n_layers) is the published fix for the depth
degeneration that makes deep Pre-LN models learn slowly. This script reruns a
tier with residual_scaled=True and writes to <shape>_res_s<seed> so the two
versions can be compared directly.

Everything else (data, tokens, batch, learning rate rule, seed) is identical
to the main grid, so any change is attributable to the residual scaling.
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


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "res_control.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=["p30_deep", "p30_mid", "p30_wide"])
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    selected = [s for s in SHAPES if s["name"] in args.shapes]
    if not selected:
        raise SystemExit("no shapes selected")

    for s in selected:
        out = os.path.join(RUNS, f"{s['name']}_res_s{args.seed}")
        if os.path.exists(os.path.join(out, "summary.json")):
            log(f"skip {s['name']}: summary exists")
            continue
        os.makedirs(out, exist_ok=True)

        cfg = to_model_config(s)
        cfg.residual_scaled = True
        cfg_path = os.path.join(out, "model_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)

        tokens = shape_tokens(s)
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
            "--lr", "3e-4",
            "--lr-scale", "sqrt",
            "--eval-every", str(eval_every),
            "--log-every", "50",
            "--seed", str(args.seed),
        ]
        ckpt = os.path.join(out, "ckpt.pt")
        if os.path.exists(ckpt):
            cmd += ["--resume", ckpt]

        log(f"RUN {s['name']}_res s{args.seed} params={shape_params(s)/1e6:.2f}M "
            f"tokens={tokens/1e6:.1f}M steps={steps} residual_scaled=True")
        subprocess.run(cmd, cwd=SRC, check=True)

    log(f"done: {len(selected)} shapes")


if __name__ == "__main__":
    main()
