#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""PyTorch-level stock vs unlocked benchmarks. One JSON object per line on stdout.

  matmul  FP16/BF16 (FP32 accumulate) and TF32 GEMMs through torch.matmul
  fp8     E4M3 GEMM through torch._scaled_mm, FP32 and fast accumulation
  sdpa    flash attention (BF16, causal), forward and forward+backward
  train   BF16 autocast training step of a small decoder-only transformer

TunableOp is controlled from outside with PYTORCH_TUNABLEOP_ENABLED etc.; the
value is recorded in every record so runs with and without it can be told apart.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
import torch.nn.functional as F


def emit(**rec):
    rec["tunableop"] = os.environ.get("PYTORCH_TUNABLEOP_ENABLED", "0")
    print(json.dumps(rec), flush=True)


def timed(fn, warmup: int, iters: int, repeats: int) -> list[float]:
    """Median-friendly list of per-iteration seconds, one per repeat."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        out.append(start.elapsed_time(end) / 1000 / iters)
    return out


def summary(times: list[float], flops: float) -> dict:
    med = statistics.median(times)
    return {"seconds_median": med, "tflops_median": flops / med / 1e12,
            "tflops_all": [round(flops / t / 1e12, 2) for t in times]}


def bench_matmul(sizes, repeats):
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    for name, dtype, tf32 in (("fp16", torch.float16, False), ("bf16", torch.bfloat16, False),
                              ("tf32", torch.float32, True)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        for n in sizes:
            a = torch.randn(n, n, device="cuda", dtype=dtype)
            b = torch.randn(n, n, device="cuda", dtype=dtype)
            iters = max(3, int(2e13 / (2 * n**3)))
            t = timed(lambda: torch.matmul(a, b), warmup=3, iters=iters, repeats=repeats)
            emit(bench="matmul", dtype=name, m=n, n=n, k=n, **summary(t, 2 * n**3))
            del a, b
    torch.backends.cuda.matmul.allow_tf32 = False


def bench_fp8(sizes, repeats):
    for n in sizes:
        a = torch.randn(n, n, device="cuda").to(torch.float8_e4m3fn)
        b = torch.randn(n, n, device="cuda").to(torch.float8_e4m3fn).t()  # column-major
        one = torch.ones((), device="cuda")
        for fast in (False, True):
            def run():
                return torch._scaled_mm(a, b, scale_a=one, scale_b=one,
                                        out_dtype=torch.bfloat16, use_fast_accum=fast)
            iters = max(3, int(4e13 / (2 * n**3)))
            t = timed(run, warmup=3, iters=iters, repeats=repeats)
            emit(bench="fp8", dtype="e4m3", accumulate="fast" if fast else "fp32",
                 m=n, n=n, k=n, **summary(t, 2 * n**3))
        del a, b


def bench_sdpa(repeats, batch=8, heads=32, seq=4096, dim=128):
    q, k, v = (torch.randn(batch, heads, seq, dim, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3))
    flops_fwd = 4 * batch * heads * seq * seq * dim / 2  # causal halves the work
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        t = timed(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
                  warmup=3, iters=10, repeats=repeats)
        emit(bench="sdpa", mode="fwd", dtype="bf16", batch=batch, heads=heads, seq=seq, dim=dim,
             **summary(t, flops_fwd))

        def fwd_bwd():
            F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
        t = timed(fwd_bwd, warmup=3, iters=5, repeats=repeats)
        emit(bench="sdpa", mode="fwd+bwd", dtype="bf16", batch=batch, heads=heads, seq=seq,
             dim=dim, **summary(t, flops_fwd * 3.5))


class Block(torch.nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        self.qkv, self.proj = torch.nn.Linear(d, 3 * d), torch.nn.Linear(d, d)
        self.up, self.down = torch.nn.Linear(d, 4 * d), torch.nn.Linear(4 * d, d)

    def forward(self, x):
        b, s, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, s, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, s, d))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


def bench_train(repeats, layers=12, d=1024, heads=16, seq=2048, batch=8, vocab=32000):
    torch.manual_seed(0)
    emb = torch.nn.Embedding(vocab, d)
    model = torch.nn.Sequential(*[Block(d, heads) for _ in range(layers)], torch.nn.LayerNorm(d),
                                torch.nn.Linear(d, vocab)).cuda()
    emb = emb.cuda()
    params = list(emb.parameters()) + list(model.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, fused=True)
    x = torch.randint(0, vocab, (batch, seq), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(emb(x))
            loss = F.cross_entropy(logits.view(-1, vocab).float(), x.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    t = timed(step, warmup=5, iters=10, repeats=repeats)
    n_params = sum(p.numel() for p in params)
    tokens = batch * seq
    rec = summary(t, 6 * n_params * tokens)
    emit(bench="train", dtype="bf16-autocast", layers=layers, d_model=d, seq=seq, batch=batch,
         params=n_params, tokens_per_s=tokens / rec["seconds_median"], **rec)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="*", default=["matmul", "fp8", "sdpa", "train"])
    p.add_argument("--sizes", type=int, nargs="*", default=[4096, 8192, 16384])
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    emit(bench="env", torch=torch.__version__, cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()))
    t0 = time.time()
    if "matmul" in a.only:
        bench_matmul(a.sizes, a.repeats)
    if "fp8" in a.only:
        bench_fp8(a.sizes, a.repeats)
    if "sdpa" in a.only:
        bench_sdpa(a.repeats)
    if "train" in a.only:
        bench_train(a.repeats)
    emit(bench="done", seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
