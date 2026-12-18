"""After the pilot finishes, add a pure FP16 baseline and regenerate the analysis."""
import json
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "src")
DATA = os.path.join(BASE, "data")
TOKENS = os.path.join(DATA, "tokens")
RUNS = os.path.join(BASE, "runs")
RESULTS = os.path.join(BASE, "results")
LOGS = os.path.join(BASE, "logs")
PY = sys.executable
SHAPES = ["shape16", "shape32", "shape64"]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOGS, "post_pilot.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd):
    log("RUN " + " ".join(cmd))
    subprocess.run(cmd, cwd=SRC, check=True)


def wait_for(path, timeout_s=12 * 3600):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if os.path.exists(path):
            return True
        time.sleep(120)
    return False


def main():
    os.makedirs(LOGS, exist_ok=True)
    summary = os.path.join(RESULTS, "pilot_summary.json")
    if not wait_for(summary):
        log("pilot summary not found, giving up")
        return
    log("pilot finished, adding FP16 baselines")

    for shape in SHAPES:
        ckpt = os.path.join(RUNS, shape, "ckpt.pt")
        if not os.path.exists(ckpt):
            log(f"missing {ckpt}")
            continue
        target = os.path.join(RESULTS, shape, "quant_b16_e16_g128.json")
        if os.path.exists(target):
            log(f"skip FP16 {shape}")
            continue
        run(
            [
                PY,
                "quantize.py",
                "--ckpt",
                ckpt,
                "--data-dir",
                TOKENS,
                "--out",
                os.path.join(RESULTS, shape),
                "--body-bits",
                "16",
                "--embed-bits",
                "16",
                "--group-size",
                "128",
            ]
        )

    run([PY, "analyze_pilot.py"])
    log("post-pilot done")


if __name__ == "__main__":
    main()
