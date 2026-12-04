#!/usr/bin/env python3
"""CUDA-graph-captured microbenchmark of sm80_bf16_ll_gemm vs F.linear across
Qwen4-35B-A3B BF16 shapes in hot-L2 and cold-L2 (48 MiB flush) regimes."""
import json, torch
import torch.nn.functional as F
from vllm.models.qwen4_exp.nvidia.ops.ll_gemm_sm80 import sm80_bf16_ll_gemm, use_sm80_bf16_ll_gemm

SHAPES = [
    (248320, 2048, "lm_head"),
    (12288, 2048, "gdn_in_proj_qkvz"),
    (10240, 2048, "qsa_qkv_proj"),
    (2048, 4096, "attn_out_proj"),
    (1024, 2048, "shared_gate_up"),
    (2048, 512, "shared_down"),
    (2048, 2048, "mtp_fc"),
    (256, 2048, "moe_router"),
    (64, 2048, "gdn_in_proj_ba"),
    (68, 8192, "hc_down_inject"),
    (8192, 64, "hc_up"),
]
MS = [1, 2, 3, 4, 8, 16]
dev = torch.device("cuda:0")
flush = torch.empty((12 * 1024 * 1024,), dtype=torch.int32, device=dev)


def bench_graph(fn, iters=40, cold=False):
    # Warmup (allocates persistent workspace BEFORE graph capture!)
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    s_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if cold:
            flush.zero_()
        s_ev[i].record()
        g.replay()
        e_ev[i].record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(s_ev, e_ev))
    return ts[len(ts) // 2]


results = []
allowed = []
for n, k, name in SHAPES:
    w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.02
    max_win_m = 0
    row = {"shape": [n, k], "name": name, "m": {}}
    for m in MS:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        if not use_sm80_bf16_ll_gemm(x, w):
            continue
        out_lin = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        out_ll = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        ref = F.linear(x, w)
        got = sm80_bf16_ll_gemm(x, w)
        max_diff = (ref.float() - got.float()).abs().max().item()
        hot_lin = bench_graph(lambda: torch.mm(x, w.t(), out=out_lin), iters=40, cold=False)
        hot_ll = bench_graph(lambda: sm80_bf16_ll_gemm(x, w, out=out_ll), iters=40, cold=False)
        cold_lin = bench_graph(lambda: torch.mm(x, w.t(), out=out_lin), iters=25, cold=True)
        cold_ll = bench_graph(lambda: sm80_bf16_ll_gemm(x, w, out=out_ll), iters=25, cold=True)
        win = (cold_ll < cold_lin * 0.96) and (hot_ll <= hot_lin * 1.02)
        row["m"][str(m)] = {
            "hot_lin_us": round(hot_lin, 2),
            "hot_ll_us": round(hot_ll, 2),
            "cold_lin_us": round(cold_lin, 2),
            "cold_ll_us": round(cold_ll, 2),
            "max_diff": round(max_diff, 6),
            "win": win,
        }
        print(f"{name:18s} ({n:6d},{k:4d}) M={m:2d}: hot {hot_lin:6.1f}->{hot_ll:6.1f}us  cold {cold_lin:6.1f}->{cold_ll:6.1f}us  win={win}")
    # Keep shape up to largest M >= 3 (MTP k=2 verify has M=3!) where cold_ll wins
    for m in MS:
        info = row["m"].get(str(m))
        if info and info["win"]:
            max_win_m = m
        elif m <= 3:
            max_win_m = 0
            break
        else:
            break
    row["max_win_m"] = max_win_m
    if max_win_m > 0:
        allowed.append(f"{n},{k}:{max_win_m}")
    results.append(row)

spec = ";".join(allowed)
json.dump({"allowed_spec": spec, "results": results}, open("/models/qwen4-35b-a3b/receipts/ll-gemm-sm80-microbench.json", "w"), indent=2)
print("RECOMMENDED_LL_SHAPES=" + spec)
