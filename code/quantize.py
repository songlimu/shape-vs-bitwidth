"""Post-training RTN quantization and evaluation for a trained TinyLM checkpoint.

评估口径：
- full   ：整份验证集按顺序切成互不重叠的窗口，每次都是同一批 token（默认）
- subset ：从固定种子抽 eval-iters 个窗口，不同配置之间也共用同一批样本
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from config import ModelConfig
from model import TinyLM


def fake_quant_weight_(w, bits, group_size=128, layout="flat"):
    """Symmetric RTN on groups of `group_size` weights.

    layout="flat": flatten the matrix and group every `group_size` elements;
                   groups can span output rows, so the effective quantization
                   depends on whether in_features is a multiple of 128.
    layout="row":  group along the input dimension within each output row,
                   which is the standard per-channel grouping and does not
                   couple the quantizer to the model width.
    """
    if bits >= 16:
        return
    orig = w.data
    qmax = 2 ** (bits - 1) - 1
    if layout == "row" and orig.ndim == 2:
        rows, cols = orig.shape
        pad = (group_size - cols % group_size) % group_size
        x = orig.reshape(rows, cols).float()
        if pad:
            x = torch.cat([x, x[:, -1:].repeat(1, pad)], dim=1)
        g = x.view(rows, -1, group_size)
        scale = g.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / qmax
        q = torch.round(g / scale).clamp(-qmax, qmax)
        out = (q * scale).view(rows, -1)[:, :cols].reshape(orig.shape)
        w.data.copy_(out.to(w.dtype))
        return
    flat = orig.reshape(-1).float()
    n = flat.numel()
    pad = (group_size - n % group_size) % group_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device)])
    g = flat.view(-1, group_size)
    scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.round(g / scale).clamp(-qmax, qmax)
    out = (q * scale).reshape(-1)[:n].reshape(orig.shape)
    w.data.copy_(out.to(w.dtype))


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = TinyLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt


def build_eval_index(n_tokens, batch, seq, mode="full", iters=0, seed=20261127):
    """返回形状 (窗口数, batch, seq) 的 token 下标。

    full 模式覆盖整份验证集，窗口首尾相接、互不重叠，剩余不足一个窗口的尾部丢掉。
    """
    window = batch * seq
    n = max((n_tokens - 1) // window, 1)
    idx = np.arange(n * window, dtype=np.int64).reshape(n, batch, seq)
    if mode == "subset" and 0 < iters < n:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(n, size=iters, replace=False))
        idx = idx[keep]
    return np.ascontiguousarray(idx)


@torch.no_grad()
def evaluate_windows(model, val, eval_idx, device):
    """逐窗口的负对数似然，长度为 eval_idx.shape[0]，供配对 bootstrap 使用。"""
    losses = []
    for block in eval_idx:
        x = torch.from_numpy(np.asarray(val[block], dtype=np.int64)).to(device)
        y = torch.from_numpy(np.asarray(val[block + 1], dtype=np.int64)).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    return np.asarray(losses, dtype=np.float64)


@torch.no_grad()
def evaluate(model, val, eval_idx, device):
    """在固定的 eval_idx 上算平均负对数似然，所有窗口等长，按窗口平均即按 token 平均。"""
    return float(evaluate_windows(model, val, eval_idx, device).mean())


def quantize_model(model, body_bits, embed_bits, group_size, layout="flat"):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name != "lm_head":
            fake_quant_weight_(module.weight, body_bits, group_size, layout)
    if embed_bits < 16:
        fake_quant_weight_(model.embed.weight, embed_bits, group_size, layout)


def model_size_mb(model, body_bits, embed_bits):
    embed_params = model.embed.weight.numel()
    total_params = sum(p.numel() for p in model.parameters())
    norm_params = sum(p.numel() for n, p in model.named_parameters() if p.ndim < 2)
    body_matrix = total_params - embed_params - norm_params
    bits = body_matrix * body_bits + embed_params * embed_bits + norm_params * 16
    return bits / 8 / 1e6, {
        "embed_params": embed_params,
        "body_matrix_params": body_matrix,
        "norm_params": norm_params,
        "total_params": total_params,
    }


@torch.no_grad()
def latency(model, val, batch, seq, device, iters=10):
    x, _ = get_random_batch(val, batch, seq, device)
    for _ in range(3):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    return dt, batch * seq / dt


def get_random_batch(data, batch, seq, device):
    """只给延迟测量用，和精度评估无关。"""
    ix = np.random.randint(0, len(data) - seq - 1, size=batch, dtype=np.int64)
    offsets = ix[:, None] + np.arange(seq)
    x = torch.from_numpy(data[offsets].astype(np.int64)).to(device)
    y = torch.from_numpy(data[offsets + 1].astype(np.int64)).to(device)
    return x, y


def load_val(data_dir):
    meta_path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(meta_path):
        meta_path = os.path.join(data_dir, "tokens", "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return np.memmap(meta["val_bin"], dtype=np.dtype(meta.get("dtype", "uint16")), mode="r")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--body-bits", type=int, default=4)
    p.add_argument("--embed-bits", type=int, default=8)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--layout", choices=["flat", "row"], default="flat")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--eval-mode", choices=["full", "subset"], default="full")
    p.add_argument("--eval-iters", type=int, default=0, help="subset 模式的窗口数，0 表示全部")
    p.add_argument("--eval-seed", type=int, default=20261127)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    val = load_val(args.data_dir)
    eval_idx = build_eval_index(
        len(val), args.batch, args.seq, mode=args.eval_mode,
        iters=args.eval_iters, seed=args.eval_seed,
    )
    eval_tokens = int(eval_idx.size)

    model, cfg, ckpt = load_model(args.ckpt, args.device)
    loss_fp = evaluate(model, val, eval_idx, args.device)
    size_fp, parts = model_size_mb(model, 16, 16)
    lat_fp, tps_fp = latency(model, val, args.batch, args.seq, args.device)
    base = {
        "eval_mode": args.eval_mode,
        "eval_seed": args.eval_seed,
        "eval_batches": int(eval_idx.shape[0]),
        "eval_tokens": eval_tokens,
        "fp16_val_loss": loss_fp,
        "fp16_val_ppl": math.exp(loss_fp),
    }

    model, cfg, ckpt = load_model(args.ckpt, args.device)
    quantize_model(model, args.body_bits, args.embed_bits, args.group_size, args.layout)
    loss_q = evaluate(model, val, eval_idx, args.device)
    size_q, _ = model_size_mb(model, args.body_bits, args.embed_bits)
    result = {
        "config": cfg.to_dict(),
        "params": parts["total_params"],
        "body_bits": args.body_bits,
        "embed_bits": args.embed_bits,
        "group_size": args.group_size,
        "layout": args.layout,
        "val_loss": loss_q,
        "val_ppl": math.exp(loss_q),
        "delta_loss": loss_q - loss_fp,
        "size_mb": size_q,
        "latency_s": lat_fp,
        "tokens_per_s": tps_fp,
        "latency_note": "在 FP16 权重上测，模拟量化不改变计算精度，各位宽延迟相同",
        **base,
    }
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(
        args.out, f"quant_b{args.body_bits}_e{args.embed_bits}_g{args.group_size}.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
