"""Two short validation runs before the main grid.

- p30_deep: 6M tokens, checks that a 30-layer narrow model trains stably.
- p100_wide: 2M tokens at batch 8 with accumulation 2, checks 8 GB memory.

Outputs go to runs_test/, separate from runs_main/ so the real runs are not
polluted with short checkpoints.
"""
import json
import os
import subprocess
import sys

from main_shapes import SHAPES, to_model_config

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data_v21")
RUNS = os.path.join(BASE, "runs_test")
LOGS = os.path.join(BASE, "logs")
PY = sys.executable

TESTS = [
    ("p30_deep", 6_000_000, 16, 1),
    ("p100_wide", 2_000_000, 8, 2),
]


def main():
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    for name, tokens, batch, accum in TESTS:
        shape = next(s for s in SHAPES if s["name"] == name)
        cfg_path = os.path.join(RUNS, name + ".json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(to_model_config(shape).to_dict(), f, ensure_ascii=False, indent=2)
        out = os.path.join(RUNS, name)
        log_path = os.path.join(LOGS, f"test_{name}.log")
        cmd = [
            PY, "train.py",
            "--data-dir", DATA,
            "--out", out,
            "--config", cfg_path,
            "--tokens", str(tokens),
            "--batch", str(batch),
            "--seq", "512",
            "--grad-accum", str(accum),
            "--lr", "3e-4",
            "--lr-scale", "sqrt",
            "--eval-every", "500",
            "--log-every", "50",
            "--seed", "7",
        ]
        print("RUN", " ".join(cmd), flush=True)
        with open(log_path, "a", encoding="utf-8") as log:
            subprocess.run(cmd, cwd=SRC, check=True, stdout=log, stderr=subprocess.STDOUT)
        print("done", name, flush=True)


if __name__ == "__main__":
    sys.exit(main())
