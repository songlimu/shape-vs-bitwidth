"""Isolate where the per-step time goes for the tiny models.

Variants, all with the same model and optimizer:
  fixed    same batch every step (no data path)          -> pure compute + launch
  fresh    new random batch on the GPU each step         -> adds allocation
  h2d      numpy random batch copied to the GPU each step-> adds host->device
  memmap   real get_batch from the token file            -> adds the real data path
  memmap_log  memmap plus a metrics line every 50 steps  -> adds logging

Also sweeps batch size for the memmap variant, since a fixed per-step overhead and
per-token compute scale differently with batch.
"""
import json
import math
import os
import time

import numpy as np
import torch

from config import ModelConfig
from model import TinyLM

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(BASE, "runs_main", "p6_d05_s1234", "model_config.json")
TOKENS = os.path.join(BASE, "data_v21_4k", "tokens", "train.bin")
SEQ = 512
STEPS = 40


def make():
    cfg = ModelConfig(**json.load(open(CFG)))
    model = TinyLM(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95))
    return model, opt


def step(model, opt, x, y):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)


def run(tag, batch, getter, log_every=0):
    model, opt = make()
    torch.cuda.synchronize()
    for i in range(3):
        x, y = getter(batch)
        step(model, opt, x, y)
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(STEPS):
        x, y = getter(batch)
        step(model, opt, x, y)
        if log_every and (i + 1) % log_every == 0:
            with open(os.path.join(BASE, "logs", "speed_probe.log"), "a") as f:
                f.write(f"{tag} probe line {i+1}\n")
    torch.cuda.synchronize()
    dt = (time.time() - t0) / STEPS
    tok = batch * SEQ / dt
    print(f"{tag:<12} batch={batch:>2}  {dt*1000:7.1f} ms/step  {tok:>8,.0f} tok/s")
    del model, opt
    torch.cuda.empty_cache()


def main():
    cfg = ModelConfig(**json.load(open(CFG)))
    x0 = torch.randint(0, cfg.vocab_size, (16, SEQ), device="cuda")
    y0 = torch.randint(0, cfg.vocab_size, (16, SEQ), device="cuda")
    data = np.memmap(TOKENS, dtype=np.uint16, mode="r")

    def fixed(b):
        return x0[:b], y0[:b]

    def fresh(b):
        return (torch.randint(0, cfg.vocab_size, (b, SEQ), device="cuda"),
                torch.randint(0, cfg.vocab_size, (b, SEQ), device="cuda"))

    def h2d(b):
        a = np.random.randint(0, cfg.vocab_size, (b, SEQ), dtype=np.int64)
        return (torch.from_numpy(a).cuda(), torch.from_numpy(a).cuda())

    def memmap(b):
        ix = np.random.randint(0, len(data) - SEQ - 1, size=b, dtype=np.int64)
        off = ix[:, None] + np.arange(SEQ)
        x = torch.from_numpy(data[off].astype(np.int64)).cuda()
        return x, x

    run("fixed", 16, fixed)
    run("fresh", 16, fresh)
    run("h2d", 16, h2d)
    run("memmap", 16, memmap)
    run("memmap_log", 16, memmap, log_every=50)
    for b in (8, 16, 32, 64):
        run("memmap", b, memmap)


if __name__ == "__main__":
    main()
