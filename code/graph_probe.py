"""CUDA-graph probe: capture fwd+zero+backward, optimizer outside.

Three runs on identical data and seeds:
  eager_a, eager_b  -> noise floor (bf16 nondeterminism / atomics)
  graph             -> must land inside that noise floor

Each run has a timed phase without reading the loss every step (no forced
sync), and a short recorded phase that stores per-step losses for comparison.
"""
import argparse
import sys
import time

import numpy as np
import torch

from config import ModelConfig
from model import TinyLM
from en_shapes import SHAPES, to_model_config

p = argparse.ArgumentParser()
p.add_argument("--shape", default="e3_d09")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--seq", type=int, default=512)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--warmup", type=int, default=10)
args = p.parse_args()

cfg = ModelConfig(**to_model_config([s for s in SHAPES if s["name"] == args.shape][0]).to_dict())
B, T = args.batch, args.seq
PARAMS = list(range(0))  # placeholder


def make():
    torch.manual_seed(1234)
    m = TinyLM(cfg).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95))
    return m, opt


def batches(n):
    rng = np.random.default_rng(999)
    return [(torch.from_numpy(rng.integers(0, 256, (B, T), dtype=np.int64)).cuda(),
             torch.from_numpy(rng.integers(0, 256, (B, T), dtype=np.int64)).cuda())
            for _ in range(n)]


def loss_of(m, x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = m(x, y)
    return loss


def zero_grads(m):
    for p in m.parameters():
        if p.grad is not None:
            p.grad.zero_()


def full_step(m, opt, x, y):
    opt.zero_grad(set_to_none=True)
    loss = loss_of(m, x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    return loss


def run_eager(record):
    m, opt = make()
    data = batches(args.warmup + args.steps)
    for x, y in data[:args.warmup]:
        full_step(m, opt, x, y)
    torch.cuda.synchronize()
    losses = []
    t0 = time.time()
    for x, y in data[args.warmup:]:
        l = full_step(m, opt, x, y)
        if record:
            losses.append(l.item())
    torch.cuda.synchronize()
    dt = (time.time() - t0) / args.steps
    state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    del m, opt
    torch.cuda.empty_cache()
    return dt, losses, state


def run_graph(record):
    m, opt = make()
    data = batches(args.warmup + args.steps)
    for x, y in data[:args.warmup]:
        full_step(m, opt, x, y)
    sx = torch.zeros((B, T), dtype=torch.long, device="cuda")
    sy = torch.zeros((B, T), dtype=torch.long, device="cuda")

    def fwd_bwd():
        zero_grads(m)
        loss = loss_of(m, sx, sy)
        loss.backward()
        return loss

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for x, y in data[:3]:
            sx.copy_(x); sy.copy_(y)
            fwd_bwd()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        loss_static = fwd_bwd()

    losses = []
    t0 = time.time()
    for x, y in data[args.warmup:]:
        sx.copy_(x); sy.copy_(y)
        g.replay()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if record:
            losses.append(loss_static.item())
    torch.cuda.synchronize()
    dt = (time.time() - t0) / args.steps
    state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    del m, opt
    torch.cuda.empty_cache()
    return dt, losses, state


# speed (no per-step sync)
dt_a, _, _ = run_eager(record=False)
dt_g, _, _ = run_graph(record=False)
print(f"speed  eager {dt_a*1000:6.1f} ms/step {B*T/dt_a:>9,.0f} tok/s", flush=True)
print(f"speed  graph {dt_g*1000:6.1f} ms/step {B*T/dt_g:>9,.0f} tok/s  "
      f"({dt_a/dt_g:.2f}x)", flush=True)

# equivalence
_, la, sa = run_eager(record=True)
_, lb, sb = run_eager(record=True)
_, lg, sg = run_graph(record=True)
la, lb, lg = np.array(la), np.array(lb), np.array(lg)
noise = np.abs(la - lb)
print(f"eager-vs-eager noise: max {noise.max():.2e} mean {noise.mean():.2e}", flush=True)
diff = np.abs(la - lg)
print(f"eager-vs-graph diff : max {diff.max():.2e} mean {diff.mean():.2e}", flush=True)
w_noise = max((sa[k].float() - sb[k].float()).abs().max().item() for k in sa)
w_diff = max((sa[k].float() - sg[k].float()).abs().max().item() for k in sa)
print(f"weight: noise {w_noise:.2e}  graph-vs-eager {w_diff:.2e}", flush=True)
