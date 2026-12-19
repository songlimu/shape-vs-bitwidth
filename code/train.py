"""Train a small Llama-style language model on a tokenised byte stream."""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from config import ModelConfig, count_params, make_config
from model import TinyLM


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target-params", type=int, default=50_000_000)
    p.add_argument("--aspect", type=float, default=32.0)
    p.add_argument("--mlp-ratio", type=float, default=3.5)
    p.add_argument("--residual-scaled", action="store_true")
    p.add_argument("--config", default=None, help="optional config JSON")
    p.add_argument("--tokens", type=int, default=10_000_000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-scale", choices=["none", "sqrt", "inverse"], default="sqrt")
    p.add_argument("--warmup", type=float, default=0.02)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--init-scale", type=float, default=1.0,
                   help="init std multiplier; for muP use sqrt(128/d_model)")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--resume", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cuda-graph", action="store_true",
                   help="capture zero+fwd+bwd in a CUDA graph; optimizer stays outside")
    return p.parse_args()


def load_data(data_dir):
    meta_path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(meta_path):
        meta_path = os.path.join(data_dir, "tokens", "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    dtype = np.dtype(meta.get("dtype", "uint16"))
    train = np.memmap(meta["train_bin"], dtype=dtype, mode="r")
    val = np.memmap(meta["val_bin"], dtype=dtype, mode="r")
    # Honour the token counts recorded in meta: during a TOPUP build the file
    # grows while training runs, and every run must see the same fixed prefix.
    if meta.get("train_tokens") is not None:
        train = train[: int(meta["train_tokens"])]
    if meta.get("val_tokens") is not None:
        val = val[: int(meta["val_tokens"])]
    return meta, train, val


def get_batch(data, batch, seq, device):
    # int64: the 4k corpus is 2.63B tokens, past the int32 range of randint's default.
    ix = np.random.randint(0, len(data) - seq - 1, size=batch, dtype=np.int64)
    offsets = ix[:, None] + np.arange(seq)
    x = torch.from_numpy(data[offsets].astype(np.int64)).to(device)
    y = torch.from_numpy(data[offsets + 1].astype(np.int64)).to(device)
    return x, y


@torch.no_grad()
def evaluate(model, val, batch, seq, device, iters=20):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(val, batch, seq, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    meta, train_data, val_data = load_data(args.data_dir)
    vocab_size = meta["vocab_size"]

    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = ModelConfig(**json.load(f))
    else:
        cfg, n = make_config(
            args.target_params,
            args.aspect,
            args.mlp_ratio,
            vocab_size,
            max_seq_len=args.seq,
            residual_scaled=args.residual_scaled,
        )
        print(f"searched config params={n/1e6:.2f}M")

    model = TinyLM(cfg, init_scale=args.init_scale).to(args.device)
    n_params = count_params(cfg)
    print(json.dumps({"config": cfg.to_dict(), "params": n_params}, ensure_ascii=False))

    lr = args.lr
    if args.lr_scale == "sqrt":
        lr *= math.sqrt(512.0 / cfg.d_model)
    elif args.lr_scale == "inverse":
        lr *= 512.0 / cfg.d_model

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, args.beta2),
    )

    tokens_per_step = args.batch * args.seq * args.grad_accum
    total_steps = max(1, args.tokens // tokens_per_step)
    warmup_steps = max(1, int(total_steps * args.warmup))

    def lr_at(step):
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr_ratio * lr + (1.0 - args.min_lr_ratio) * lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    start_step = 0
    tokens_seen = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=args.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        tokens_seen = ckpt["tokens_seen"]
        # Restore the data-order RNG so a resumed run sees the same batch
        # sequence as an uninterrupted one (older ckpts lack these keys).
        if "np_rng" in ckpt:
            np.random.set_state(ckpt["np_rng"])
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"].cpu())
        print(f"resumed from {args.resume} at step {start_step}")

    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)
    metrics_path = os.path.join(args.out, "metrics.jsonl")
    log_path = os.path.join(args.out, "train.log")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    graph = None
    if args.cuda_graph:
        assert args.grad_accum == 1, "cuda-graph mode expects grad_accum=1"
        static_x = torch.zeros((args.batch, args.seq), dtype=torch.long, device=args.device)
        static_y = torch.zeros_like(static_x)

        def _step_ops():
            for prm in model.parameters():
                if prm.grad is not None:
                    prm.grad.zero_()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, l_ = model(static_x, static_y)
            l_.backward()
            return l_

        # Prime .grad buffers, then warm up on a side stream before capturing.
        _x, _y = get_batch(train_data, args.batch, args.seq, args.device)
        static_x.copy_(_x); static_y.copy_(_y)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, _l = model(static_x, static_y)
        _l.backward()
        del _l
        torch.cuda.synchronize()
        _s = torch.cuda.Stream()
        _s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(_s):
            for _ in range(3):
                _step_ops()
        torch.cuda.current_stream().wait_stream(_s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_loss = _step_ops()

    t0 = time.time()
    last_log = time.time()
    # Kept on the GPU: pulling the loss back every micro-step forces a sync and
    # stalls the pipeline, which costs a lot on these tiny models.
    running = torch.zeros((), device=args.device)
    for step in range(start_step, total_steps):
        for pg in optimizer.param_groups:
            pg["lr"] = lr_at(step)
        if graph is not None:
            x, y = get_batch(train_data, args.batch, args.seq, args.device)
            static_x.copy_(x); static_y.copy_(y)
            graph.replay()
            loss = static_loss
            running = running + loss.detach()
            tokens_seen += args.batch * args.seq
        else:
            for _ in range(args.grad_accum):
                x, y = get_batch(train_data, args.batch, args.seq, args.device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                    loss = loss / args.grad_accum
                loss.backward()
                running = running + loss.detach()
                tokens_seen += args.batch * args.seq
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if graph is None:
            optimizer.zero_grad(set_to_none=True)

        if (step + 1) % args.log_every == 0:
            dt = time.time() - last_log
            last_log = time.time()
            msg = {
                "step": step + 1,
                "tokens": tokens_seen,
                "loss": (running / (args.log_every * args.grad_accum)).item(),
                "lr": optimizer.param_groups[0]["lr"],
                "tok_s": (args.log_every * tokens_per_step) / max(dt, 1e-6),
            }
            running = torch.zeros((), device=args.device)
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(msg) + "\n")
            print(json.dumps(msg), flush=True)

        if (step + 1) % args.eval_every == 0 or step + 1 == total_steps:
            val_loss = evaluate(model, val_data, args.batch, args.seq, args.device)
            msg = {"step": step + 1, "val_loss": val_loss, "val_ppl": math.exp(val_loss)}
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(msg) + "\n")
            print(json.dumps(msg), flush=True)
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg.to_dict(),
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "val_loss": val_loss,
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
            }
            torch.save(ckpt, os.path.join(args.out, "ckpt.pt"))

        if step + 1 == total_steps:
            break

    elapsed = time.time() - t0
    summary = {
        "config": cfg.to_dict(),
        "params": n_params,
        "steps": total_steps,
        "tokens": tokens_seen,
        "elapsed_s": elapsed,
        "tok_s": tokens_seen / max(elapsed, 1e-6),
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
