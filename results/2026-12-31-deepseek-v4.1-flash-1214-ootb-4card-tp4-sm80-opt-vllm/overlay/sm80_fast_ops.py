"""SM80 fused Triton + single-CTA CUDA fast ops for DeepSeek-V4.1-Flash-1214.

Replaces the 5 multi-kernel pure-PyTorch overlays (rms_norm, fused_add_rms_norm,
silu_and_mul / silu_and_mul_with_clamp, moe_sum, moe_align_block_size) with
single-launch CUDA-graph-capturable kernels compiled for sm_80.
"""

import hashlib
import os
import torch
from vllm.triton_utils import tl, triton

_MOE_ALIGN_MOD = None

_MOE_ALIGN_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

template <typename scalar_t>
__global__ void sm80_moe_align_block_size_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_pad,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t block_size,
    int32_t max_pad,
    int32_t n_blocks
) {
    // Supports up to 512 experts (DSV4.1 has 384).
    __shared__ int32_t counts[512];
    __shared__ int32_t offsets[512];
    __shared__ int32_t pad_start[513];

    int tid = threadIdx.x;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        counts[e] = 0;
    }
    for (int i = tid; i < max_pad; i += blockDim.x) {
        sorted_ids[i] = num_tokens;
    }
    for (int b = tid; b < n_blocks; b += blockDim.x) {
        expert_ids[b] = 0;
    }
    __syncthreads();

    for (int i = tid; i < num_tokens; i += blockDim.x) {
        int32_t e = static_cast<int32_t>(topk_ids[i]);
        if (e >= 0 && e < num_experts) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0;
        pad_start[0] = 0;
        for (int e = 0; e < num_experts; ++e) {
            int32_t c = counts[e];
            int32_t p = ((c + block_size - 1) / block_size) * block_size;
            offsets[e] = acc;
            acc += p;
            pad_start[e + 1] = acc;
        }
        num_tokens_post_pad[0] = acc;
    }
    __syncthreads();

    int32_t total_blocks = pad_start[num_experts] / block_size;
    for (int b = tid; b < total_blocks; b += blockDim.x) {
        int32_t pos = b * block_size;
        int lo = 0, hi = num_experts;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (pad_start[mid] <= pos) lo = mid;
            else hi = mid;
        }
        expert_ids[b] = lo;
    }

    for (int i = tid; i < num_tokens; i += blockDim.x) {
        int32_t e = static_cast<int32_t>(topk_ids[i]);
        if (e >= 0 && e < num_experts) {
            int32_t dst = atomicAdd(&offsets[e], 1);
            sorted_ids[dst] = i;
        }
    }
}

void sm80_moe_align(
    torch::Tensor topk_ids,
    torch::Tensor sorted_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t num_experts,
    int64_t block_size
) {
    int32_t n = static_cast<int32_t>(topk_ids.numel());
    int32_t max_pad = static_cast<int32_t>(sorted_ids.numel());
    int32_t n_blocks = static_cast<int32_t>(expert_ids.numel());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (topk_ids.scalar_type() == torch::kInt32) {
        sm80_moe_align_block_size_kernel<int32_t><<<1, 256, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(),
            sorted_ids.data_ptr<int32_t>(),
            expert_ids.data_ptr<int32_t>(),
            num_tokens_post_pad.data_ptr<int32_t>(),
            n, static_cast<int32_t>(num_experts),
            static_cast<int32_t>(block_size), max_pad, n_blocks);
    } else if (topk_ids.scalar_type() == torch::kInt64) {
        sm80_moe_align_block_size_kernel<int64_t><<<1, 256, 0, stream>>>(
            topk_ids.data_ptr<int64_t>(),
            sorted_ids.data_ptr<int32_t>(),
            expert_ids.data_ptr<int32_t>(),
            num_tokens_post_pad.data_ptr<int32_t>(),
            n, static_cast<int32_t>(num_experts),
            static_cast<int32_t>(block_size), max_pad, n_blocks);
    } else {
        auto tmp = topk_ids.to(torch::kInt32);
        sm80_moe_align_block_size_kernel<int32_t><<<1, 256, 0, stream>>>(
            tmp.data_ptr<int32_t>(),
            sorted_ids.data_ptr<int32_t>(),
            expert_ids.data_ptr<int32_t>(),
            num_tokens_post_pad.data_ptr<int32_t>(),
            n, static_cast<int32_t>(num_experts),
            static_cast<int32_t>(block_size), max_pad, n_blocks);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sm80_moe_align", &sm80_moe_align, "SM80 single-CTA moe_align_block_size");
}
"""


def _load_moe_align_mod():
    global _MOE_ALIGN_MOD
    if _MOE_ALIGN_MOD is not None:
        return _MOE_ALIGN_MOD
    from torch.utils.cpp_extension import load

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
    build = os.path.join(os.path.expanduser("~"), ".cache", "vllm", "sm80_moe_align_ext")
    os.makedirs(build, exist_ok=True)
    tag = hashlib.sha1(_MOE_ALIGN_CUDA_SRC.encode()).hexdigest()[:10]
    name = f"sm80_moe_align_{tag}"
    src = os.path.join(build, f"{name}.cu")
    if not os.path.exists(src):
        tmp = f"{src}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(_MOE_ALIGN_CUDA_SRC)
        os.replace(tmp, src)
    _MOE_ALIGN_MOD = load(
        name=name,
        sources=[src],
        build_directory=build,
        extra_cflags=["-O3", "-std=c++20"],
        extra_include_paths=["/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode",
            "arch=compute_80,code=sm_80",
        ],
        verbose=False,
    )
    return _MOE_ALIGN_MOD


def fast_moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if num_experts > 512:
        raise ValueError(f"num_experts={num_experts} exceeds 512 smem limit")
    flat = topk_ids.reshape(-1)
    if expert_map is not None:
        flat = expert_map[flat]
    if not flat.is_contiguous():
        flat = flat.contiguous()
    n = flat.numel()
    dev = flat.device
    max_pad = n + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_pad = ((max_pad + block_size - 1) // block_size) * block_size
    n_blocks = (max_pad + block_size - 1) // block_size
    sorted_ids = torch.empty((max_pad,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty((n_blocks,), dtype=torch.int32, device=dev)
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=dev)
    _load_moe_align_mod().sm80_moe_align(
        flat, sorted_ids, expert_ids, num_tokens_post_pad, num_experts, block_size
    )
    return sorted_ids, expert_ids, num_tokens_post_pad


@triton.jit
def _rms_norm_kernel(
    out_ptr,
    in_ptr,
    w_ptr,
    in_stride,
    out_stride,
    eps,
    N_COLS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N_COLS
    x = tl.load(in_ptr + row * in_stride + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N_COLS
    y = x * tl.rsqrt(var + eps)
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    tl.store(out_ptr + row * out_stride + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_add_rms_norm_kernel(
    in_ptr,
    res_ptr,
    w_ptr,
    in_stride,
    res_stride,
    eps,
    N_COLS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N_COLS
    x = tl.load(in_ptr + row * in_stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + row * res_stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = x + r
    tl.store(res_ptr + row * res_stride + cols, r.to(res_ptr.dtype.element_ty), mask=mask)
    var = tl.sum(r * r, axis=0) / N_COLS
    y = r * tl.rsqrt(var + eps)
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    tl.store(in_ptr + row * in_stride + cols, y.to(in_ptr.dtype.element_ty), mask=mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def fast_rms_norm(
    out: torch.Tensor,
    inp: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
) -> None:
    d = inp.shape[-1]
    inp_2d = inp.reshape(-1, d)
    out_2d = out.reshape(-1, d)
    rows = inp_2d.shape[0]
    if rows == 0:
        return
    block = _next_pow2(d)
    if block > 8192 or inp_2d.stride(-1) != 1 or out_2d.stride(-1) != 1:
        x = inp.to(torch.float32)
        y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + epsilon)
        if weight is not None:
            y = y * weight.to(torch.float32)
        out.copy_(y.to(out.dtype))
        return
    _rms_norm_kernel[(rows,)](
        out_2d,
        inp_2d,
        weight if weight is not None else out_2d,
        inp_2d.stride(0),
        out_2d.stride(0),
        float(epsilon),
        N_COLS=d,
        BLOCK=block,
        HAS_WEIGHT=weight is not None,
        num_warps=8 if block >= 4096 else 4,
        launch_pdl=False,
    )


def fast_fused_add_rms_norm(
    inp: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
) -> None:
    d = inp.shape[-1]
    inp_2d = inp.reshape(-1, d)
    res_2d = residual.reshape(-1, d)
    rows = inp_2d.shape[0]
    if rows == 0:
        return
    block = _next_pow2(d)
    if block > 8192 or inp_2d.stride(-1) != 1 or res_2d.stride(-1) != 1:
        r = inp.to(torch.float32) + residual.to(torch.float32)
        residual.copy_(r.to(residual.dtype))
        y = r * torch.rsqrt(r.pow(2).mean(dim=-1, keepdim=True) + epsilon)
        if weight is not None:
            y = y * weight.to(torch.float32)
        inp.copy_(y.to(inp.dtype))
        return
    _fused_add_rms_norm_kernel[(rows,)](
        inp_2d,
        res_2d,
        weight if weight is not None else inp_2d,
        inp_2d.stride(0),
        res_2d.stride(0),
        float(epsilon),
        N_COLS=d,
        BLOCK=block,
        HAS_WEIGHT=weight is not None,
        num_warps=8 if block >= 4096 else 4,
        launch_pdl=False,
    )


@triton.jit
def _silu_and_mul_kernel(
    out_ptr,
    in_ptr,
    in_stride,
    out_stride,
    d,
    limit,
    CLAMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offs < d
    base = in_ptr + row * in_stride
    g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + d + offs, mask=mask, other=0.0).to(tl.float32)
    if CLAMP:
        g = tl.minimum(g, limit)
        u = tl.clamp(u, -limit, limit)
    y = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + row * out_stride + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def fast_silu_and_mul(
    out: torch.Tensor, inp: torch.Tensor, limit: float | None = None
) -> None:
    d = out.shape[-1]
    inp_2d = inp.reshape(-1, 2 * d)
    out_2d = out.reshape(-1, d)
    rows = out_2d.shape[0]
    if rows == 0:
        return
    block = 1024
    tiles = (d + block - 1) // block
    _silu_and_mul_kernel[(rows, tiles)](
        out_2d,
        inp_2d,
        inp_2d.stride(0),
        out_2d.stride(0),
        d,
        float(limit) if limit is not None else 0.0,
        CLAMP=limit is not None,
        BLOCK=block,
        num_warps=4,
        launch_pdl=False,
    )


@triton.jit
def _moe_sum_kernel(
    in_ptr,
    out_ptr,
    in_s0,
    in_s1,
    out_s0,
    H,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = in_ptr + row * in_s0
    for k in tl.static_range(TOPK):
        acc += tl.load(base + k * in_s1 + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * out_s0 + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def fast_moe_sum(inp: torch.Tensor, out: torch.Tensor) -> None:
    rows, topk, h = inp.shape
    if rows == 0:
        return
    block = 512
    tiles = (h + block - 1) // block
    _moe_sum_kernel[(rows, tiles)](
        inp,
        out,
        inp.stride(0),
        inp.stride(1),
        out.stride(0),
        h,
        TOPK=topk,
        BLOCK=block,
        num_warps=4,
        launch_pdl=False,
    )
