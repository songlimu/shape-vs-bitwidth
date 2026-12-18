"""用固定验证样本重评全部量化配置，结果写到 results_fixed/。

每个形状只加载一次模型：先评 FP16，再把 pristine 权重复原后逐个位宽量化、评测。
所有配置（含 FP16）都在同一组 token 上评估，可以配对比较。
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

from config import ModelConfig
from model import TinyLM
from quantize import (
    build_eval_index,
    evaluate,
    load_val,
    model_size_mb,
    quantize_model,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs")
TOKENS = os.path.join(BASE, "data", "tokens")
OUT = os.path.join(BASE, "results_fixed")
LOGS = os.path.join(BASE, "logs")
SHAPES = ["shape16", "shape32", "shape64"]
CONFIGS = [
    (16, 16),
    (16, 8),
    (8, 8),
    (4, 8),
    (4, 16),
    (3, 8),
    (2, 8),
]
GROUP = 128
BATCH, SEQ = 16, 512
SEED = 20261127


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOGS, "eval_fixed.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    torch.manual_seed(SEED)
    os.makedirs(OUT, exist_ok=True)
    val = load_val(TOKENS)
    eval_idx = build_eval_index(len(val), BATCH, SEQ, mode="full", seed=SEED)
    log(f"val tokens={len(val)}  eval windows={eval_idx.shape[0]}  eval tokens={eval_idx.size}")

    rows = []
    for shape in SHAPES:
        ckpt_path = os.path.join(RUNS, shape, "ckpt.pt")
        if not os.path.exists(ckpt_path):
            log(f"missing {ckpt_path}")
            continue
        ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        cfg = ModelConfig(**ckpt["config"])
        model = TinyLM(cfg).to("cuda")
        model.load_state_dict(ckpt["model"])
        model.eval()
        pristine = {k: v.detach().clone() for k, v in model.state_dict().items()}
        params = sum(p.numel() for p in model.parameters())
        to_dict = cfg.to_dict()

        t0 = time.time()
        loss_fp = evaluate(model, val, eval_idx, "cuda")
        log(f"{shape} fp16 loss={loss_fp:.6f} ({time.time()-t0:.1f}s)")

        out_dir = os.path.join(OUT, shape)
        os.makedirs(out_dir, exist_ok=True)
        for body_bits, embed_bits in CONFIGS:
            t0 = time.time()
            model.load_state_dict(pristine)
            quantize_model(model, body_bits, embed_bits, GROUP)
            loss = loss_fp if (body_bits >= 16 and embed_bits >= 16) else evaluate(
                model, val, eval_idx, "cuda"
            )
            size_mb, _ = model_size_mb(model, body_bits, embed_bits)
            result = {
                "config": to_dict,
                "params": params,
                "body_bits": body_bits,
                "embed_bits": embed_bits,
                "group_size": GROUP,
                "val_loss": loss,
                "val_ppl": math.exp(loss),
                "delta_loss": loss - loss_fp,
                "size_mb": size_mb,
                "eval_mode": "full",
                "eval_seed": SEED,
                "eval_batches": int(eval_idx.shape[0]),
                "eval_tokens": int(eval_idx.size),
                "fp16_val_loss": loss_fp,
                "fp16_val_ppl": math.exp(loss_fp),
            }
            fn = f"quant_b{body_bits}_e{embed_bits}_g{GROUP}.json"
            with open(os.path.join(out_dir, fn), "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            result["shape"] = shape
            result["result_file"] = fn
            rows.append(result)
            log(
                f"{shape} b{body_bits}/e{embed_bits} loss={loss:.6f} "
                f"delta={loss-loss_fp:+.6f} size={size_mb:.2f}MB ({time.time()-t0:.1f}s)"
            )
        del pristine, model, ckpt
        torch.cuda.empty_cache()

    with open(os.path.join(OUT, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    log(f"done, {len(rows)} rows")


if __name__ == "__main__":
    main()
