# SPDX-License-Identifier: Apache-2.0
"""Fused SM80 block-rejection sampler (T>0 only) for Inkling-2-Mini spec decode.

Four Triton kernels replace the R8 five-kernel C++ sequence for sampled (T>0)
batches; greedy batches (the T=0 golden gate) keep the R8 path untouched.

  A  stats      grid (num_logits, nbA)   per-block max / sumexp of target and
                                           draft logits (draft rows only)
  B  prefix     grid (num_reqs,)          per draft row: lse's, clamped cumulative
                                           joint log-ratio (reference cum_log_p)
  C  residual   grid (num_reqs, K+1, nbB) per-block residual mass
                                           sum_x max(0, R_tau p(x) - q(x)) and the
                                           Gumbel-argmax partials of the residual
                                           (every draft row + the bonus row, so the
                                           verify step can pick the rejected row)
  D  verify     grid (num_reqs,)          block acceptance test (same u / h as the
                                           reference), correction token, outputs

The math is the reference block verification (vLLM rejection_sampler_utils,
as also implemented by the R8 C++ path in sm80_rejection.py): same seeds /
noise streams, same acceptance rule (cumulative joint log-ratio clamped at 0),
same residual.  Only the kernel decomposition differs, so the output
distribution is the exact target distribution.  Inputs follow the R8
convention: RAW target logits (scaled by temperature here, in fp32), draft
cache pre-temperature, drafts / positions gathered in-kernel.
"""

from __future__ import annotations

import numpy as np
import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    gumbel_noised_argmax,
    spec_step_seed,
    tl_rand32,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_global_logsumexp,
    _compute_max_and_sumexp,
)

BLOCK_A = 8192
BLOCK_B = 1024
W_STATS = 8
W_PREFIX = 4
W_RES = 4
W_VERIFY = 4


@triton.jit(do_not_specialize=["num_logits"])
def _ar_rej_stats_kernel(
    tp_max_ptr,
    tp_sum_ptr,
    tq_max_ptr,
    tq_sum_ptr,
    target_ptr,
    target_stride,
    draft_ptr,
    draft_s0,
    draft_s1,
    row_map_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    vocab_size,
    num_logits,
    nbA,
    BLOCK: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    next_pos = tl.load(
        expanded_local_pos_ptr + row + 1, mask=row + 1 < num_logits, other=0
    )
    if next_pos == 0:
        return
    step = tl.load(expanded_local_pos_ptr + row)
    req_state = tl.maximum(
        tl.load(expanded_idx_mapping_ptr + row).to(tl.int64), 0
    )
    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    b = tl.program_id(1)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    m = offs < vocab_size
    # Like the R8 path, this runs on the RAW target logits (before
    # apply_sampling_params), so the target is scaled by temp here, in fp32.
    lp = (
        tl.load(
            target_ptr + row * target_stride + offs, mask=m, other=float("-inf")
        ).to(tl.float32)
        / temp
    )
    pmax, psum = _compute_max_and_sumexp(lp)
    tl.store(tp_max_ptr + row * nbA + b, pmax)
    tl.store(tp_sum_ptr + row * nbA + b, psum)
    if HAS_DRAFT:
        crow = tl.maximum(draft_logits_row(req_state, row_map_ptr), 0)
        lq = (
            tl.load(
                draft_ptr + crow * draft_s0 + step * draft_s1 + offs,
                mask=m,
                other=float("-inf"),
            ).to(tl.float32)
            / temp
        )
        qmax, qsum = _compute_max_and_sumexp(lq)
        tl.store(tq_max_ptr + row * nbA + b, qmax)
        tl.store(tq_sum_ptr + row * nbA + b, qsum)


@triton.jit
def _ar_rej_prefix_kernel(
    cum_ptr,  # [num_reqs, K] fp32: clamped cumulative joint log-ratio through row j
    lse_ptr,  # [num_reqs, K, 2] fp32: (target lse, draft lse) of row j (scaled)
    ok_ptr,  # [num_reqs, K] int32: drafts 0..j all valid
    tp_max_ptr,
    tp_sum_ptr,
    tq_max_ptr,
    tq_sum_ptr,
    target_ptr,
    target_stride,
    draft_ptr,
    draft_s0,
    draft_s1,
    row_map_ptr,
    input_ids_ptr,
    logits_indices_ptr,
    cu_ptr,
    idx_mapping_ptr,
    temp_ptr,
    K,
    nbA,
    PAD_NB_A: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    start = tl.load(cu_ptr + req).to(tl.int64)
    end = tl.load(cu_ptr + req + 1).to(tl.int64)
    k = end - start - 1
    rs = tl.maximum(tl.load(idx_mapping_ptr + req).to(tl.int64), 0)
    temp = tl.load(temp_ptr + rs).to(tl.float32)
    crow = tl.maximum(draft_logits_row(rs, row_map_ptr), 0)
    blocks_a = tl.arange(0, PAD_NB_A)
    ma = blocks_a < nbA
    log_p_tau = 0.0
    ok = True
    for j in range(0, k):
        rj = start + j
        dj = tl.load(input_ids_ptr + tl.load(logits_indices_ptr + rj + 1)).to(
            tl.int64
        )
        ok = ok & (dj >= 0)
        djs = tl.maximum(dj, 0)
        pmax = tl.load(tp_max_ptr + rj * nbA + blocks_a, mask=ma, other=float("-inf"))
        psum = tl.load(tp_sum_ptr + rj * nbA + blocks_a, mask=ma, other=0.0)
        qmax = tl.load(tq_max_ptr + rj * nbA + blocks_a, mask=ma, other=float("-inf"))
        qsum = tl.load(tq_sum_ptr + rj * nbA + blocks_a, mask=ma, other=0.0)
        gpm = tl.max(pmax, axis=0)
        lp_lse = gpm + tl.log(tl.sum(psum * tl.exp(pmax - gpm), axis=0))
        gqm = tl.max(qmax, axis=0)
        lq_lse = gqm + tl.log(tl.sum(qsum * tl.exp(qmax - gqm), axis=0))
        lp_d = (
            tl.load(target_ptr + rj * target_stride + djs).to(tl.float32) / temp
            - lp_lse
        )
        lq_d = (
            tl.load(draft_ptr + crow * draft_s0 + j * draft_s1 + djs).to(
                tl.float32
            )
            / temp
            - lq_lse
        )
        log_p_tau = tl.minimum(log_p_tau + (lp_d - lq_d), 0.0)
        tl.store(cum_ptr + req * K + j, log_p_tau)
        tl.store(lse_ptr + (req * K + j) * 2, lp_lse)
        tl.store(lse_ptr + (req * K + j) * 2 + 1, lq_lse)
        tl.store(ok_ptr + req * K + j, ok.to(tl.int32))


@triton.jit
def _ar_rej_res_kernel(
    mass_ptr,  # [num_reqs, K1, nbB] fp32 residual-mass partials of row i (1 <= i < k)
    rval_ptr,  # [num_reqs, K1, nbB] fp32 Gumbel-argmax partials of the residual
    ridx_ptr,  # [num_reqs, K1, nbB] int32
    cum_ptr,
    lse_ptr,
    ok_ptr,
    target_ptr,
    target_stride,
    draft_ptr,
    draft_s0,
    draft_s1,
    row_map_ptr,
    logits_indices_ptr,
    positions_ptr,
    cu_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    vocab_size,
    K,
    nbB,
    BLOCK: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1)
    b = tl.program_id(2)
    start = tl.load(cu_ptr + req).to(tl.int64)
    end = tl.load(cu_ptr + req + 1).to(tl.int64)
    k = end - start - 1
    if i > k:
        return
    req_state = tl.load(idx_mapping_ptr + req).to(tl.int64)
    if req_state < 0:
        return
    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    if temp == 0.0:
        return
    # the rejected row is reached only through a valid accepted prefix
    if i > 0:
        if tl.load(ok_ptr + req * K + (i - 1)) == 0:
            return
    seed = tl.load(seed_ptr + req_state)
    row = start + i
    offs = b * BLOCK + tl.arange(0, BLOCK)
    m = offs < vocab_size
    lp = (
        tl.load(target_ptr + row * target_stride + offs, mask=m, other=float("-inf"))
        .to(tl.float32)
        / temp
    )
    pos = tl.load(positions_ptr + tl.load(logits_indices_ptr + row))
    if i < k:
        crow = tl.maximum(draft_logits_row(req_state, row_map_ptr), 0)
        log_p_tau = 0.0
        if i > 0:
            log_p_tau = tl.load(cum_ptr + req * K + (i - 1))
        lp_lse = tl.load(lse_ptr + (req * K + i) * 2)
        lq_lse = tl.load(lse_ptr + (req * K + i) * 2 + 1)
        lq = (
            tl.load(
                draft_ptr + crow * draft_s0 + i * draft_s1 + offs,
                mask=m,
                other=float("-inf"),
            )
            .to(tl.float32)
            / temp
        )
        t_lp = lp - lp_lse + log_p_tau
        d_lp = lq - lq_lse
        ratio = tl.exp(d_lp - t_lp)
        res = tl.where(ratio < 1.0, t_lp + tldevice.log1p(-ratio), float("-inf"))
        if i > 0:
            mass = tl.sum(tl.maximum(tl.exp(t_lp) - tl.exp(d_lp), 0.0), axis=0)
            tl.store(mass_ptr + (req * (K + 1) + i) * nbB + b, mass)
    else:
        res = lp
    value, idx = gumbel_noised_argmax(
        res,
        offs,
        m,
        seed,
        pos,
        temp,
        IS_DRAFTING=False,
        USE_FP64=False,
        APPLY_TEMPERATURE=False,
    )
    tl.store(rval_ptr + (req * (K + 1) + i) * nbB + b, value)
    tl.store(ridx_ptr + (req * (K + 1) + i) * nbB + b, b * BLOCK + idx)


@triton.jit
def _ar_rej_verify_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    mass_ptr,
    rval_ptr,
    ridx_ptr,
    cum_ptr,
    ok_ptr,
    draft_ptr,
    draft_s0,
    draft_s1,
    row_map_ptr,
    input_ids_ptr,
    logits_indices_ptr,
    positions_ptr,
    cu_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    seq_lens_ptr,
    prefill_len_ptr,
    K,
    nbB,
    PAD_NB_B: tl.constexpr,
    PAD_K1: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    start = tl.load(cu_ptr + req).to(tl.int64)
    end = tl.load(cu_ptr + req + 1).to(tl.int64)
    k = end - start - 1
    req_state = tl.load(idx_mapping_ptr + req).to(tl.int64)
    rs = tl.maximum(req_state, 0)
    seed = tl.load(seed_ptr + rs)

    cols = tl.arange(0, PAD_K1)
    tl.store(
        sampled_ptr + req * sampled_stride + cols,
        tl.full((PAD_K1,), -1, tl.int64),
        mask=cols < (k + 1),
    )

    blocks_b = tl.arange(0, PAD_NB_B)
    mb = blocks_b < nbB

    accepted_length = tl.zeros((), tl.int64)
    verifying = True
    for j in range(0, k):
        rj = start + j
        dj = tl.load(input_ids_ptr + tl.load(logits_indices_ptr + rj + 1)).to(
            tl.int64
        )
        verifying = verifying & (dj >= 0)
        if verifying:
            ratio_j = tl.exp(tl.load(cum_ptr + req * K + j))
            pos_j = tl.load(positions_ptr + tl.load(logits_indices_ptr + rj))
            u = tl_rand32(spec_step_seed(seed, j), pos_j, includes_zero=False)
            if j < k - 1:
                dn = tl.load(
                    input_ids_ptr + tl.load(logits_indices_ptr + rj + 2)
                ).to(tl.int64)
                if dn >= 0:
                    partials = tl.load(
                        mass_ptr + (req * (K + 1) + (j + 1)) * nbB + blocks_b,
                        mask=mb,
                        other=0.0,
                    )
                    residual_mass = tl.sum(partials, axis=0)
                    denom = residual_mass + 1.0 - ratio_j
                    h = tl.where(denom > 0.0, residual_mass / denom, 1.0)
                else:
                    h = ratio_j
            else:
                h = ratio_j
            accepted_length = tl.where(u <= h, j + 1, accepted_length)
            tl.store(sampled_ptr + req * sampled_stride + j, dj)

    ns_raw = (accepted_length + 1).to(tl.int32)
    pf_len = tl.load(prefill_len_ptr + rs)
    seq_len = tl.load(seq_lens_ptr + req)
    is_chunked = seq_len < pf_len
    ns = tl.where(is_chunked, 0, ns_raw)
    nr = tl.where(is_chunked, 0, (k + 1).to(tl.int32) - ns)

    vals = tl.load(
        rval_ptr + (req * (K + 1) + accepted_length) * nbB + blocks_b,
        mask=mb,
        other=float("-inf"),
    )
    vals = tl.where(vals != vals, float("-inf"), vals)
    bidx = tl.argmax(vals, axis=0)
    tok = tl.load(ridx_ptr + (req * (K + 1) + accepted_length) * nbB + bidx)
    tl.store(sampled_ptr + req * sampled_stride + accepted_length, tok.to(tl.int64))
    tl.store(num_sampled_ptr + req, ns)
    tl.store(num_rejected_ptr + req, nr)


_AR_REJ_WS: dict[tuple[str, int], dict[str, torch.Tensor]] = {}


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _get_ws(dev, num_logits: int, num_reqs: int, K: int, nbA: int, nbB: int):
    # One workspace per (device, K), grown monotonically to the largest shapes
    # seen.  Every in-kernel stride is per logits row / per request (independent
    # of the leading dims), so a bigger buffer addressed from its base is
    # equivalent and the memory stays bounded by the largest batch instead of
    # accumulating one entry (and one first-use cudaMalloc stall) per
    # (num_logits, num_reqs) shape under continuous batching (~270 MB over all
    # batch sizes at k=2).
    key = (str(dev), K)
    ws = _AR_REJ_WS.get(key)
    if (
        ws is None
        or ws["tp_max"].shape[1] != nbA
        or ws["mass"].shape[-1] != nbB
        or ws["tp_max"].shape[0] < num_logits
        or ws["cum"].shape[0] < num_reqs
    ):
        n_log = max(num_logits, 0 if ws is None else ws["tp_max"].shape[0])
        n_req = max(num_reqs, 0 if ws is None else ws["cum"].shape[0])
        f32 = torch.float32
        ws = {
            "tp_max": torch.empty((n_log, nbA), dtype=f32, device=dev),
            "tp_sum": torch.empty((n_log, nbA), dtype=f32, device=dev),
            "tq_max": torch.empty((n_log, nbA), dtype=f32, device=dev),
            "tq_sum": torch.empty((n_log, nbA), dtype=f32, device=dev),
            "cum": torch.empty((n_req, K), dtype=f32, device=dev),
            "lse": torch.empty((n_req, K, 2), dtype=f32, device=dev),
            "ok": torch.empty((n_req, K), dtype=torch.int32, device=dev),
            "mass": torch.empty((n_req, K + 1, nbB), dtype=f32, device=dev),
            "rval": torch.empty((n_req, K + 1, nbB), dtype=f32, device=dev),
            "ridx": torch.empty((n_req, K + 1, nbB), dtype=torch.int32, device=dev),
        }
        _AR_REJ_WS[key] = ws
    return ws


def ar_spec_rejection_sample(
    *,
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor | None,
    row_mapping: torch.Tensor | None,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    num_speculative_steps: int,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    logits_indices: torch.Tensor,
    prefill_len: torch.Tensor,
    seq_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = target_logits.device
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape
    assert draft_logits is not None, "fused AR rejection needs the draft logits cache"
    assert target_logits.stride(-1) == 1 and draft_logits.stride(-1) == 1
    K = num_speculative_steps
    K1 = K + 1
    nbA = triton.cdiv(vocab_size, BLOCK_A)
    nbB = triton.cdiv(vocab_size, BLOCK_B)
    pad_nb_a = _next_pow2(nbA)
    pad_nb_b = _next_pow2(nbB)
    ws = _get_ws(dev, num_logits, num_reqs, K, nbA, nbB)
    out_sampled = torch.empty((num_reqs, K1), dtype=torch.int64, device=dev)
    out_num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=dev)
    out_num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=dev)
    common = (
        target_logits,
        target_logits.stride(0),
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        row_mapping,
    )
    _ar_rej_stats_kernel[(num_logits, nbA)](
        ws["tp_max"],
        ws["tp_sum"],
        ws["tq_max"],
        ws["tq_sum"],
        *common,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        vocab_size,
        num_logits,
        nbA,
        BLOCK=BLOCK_A,
        HAS_DRAFT=True,
        num_warps=W_STATS,
    )
    _ar_rej_prefix_kernel[(num_reqs,)](
        ws["cum"],
        ws["lse"],
        ws["ok"],
        ws["tp_max"],
        ws["tp_sum"],
        ws["tq_max"],
        ws["tq_sum"],
        *common,
        input_ids,
        logits_indices,
        cu_num_logits,
        idx_mapping,
        temperature,
        K,
        nbA,
        PAD_NB_A=pad_nb_a,
        HAS_DRAFT=True,
        num_warps=W_PREFIX,
    )
    _ar_rej_res_kernel[(num_reqs, K1, nbB)](
        ws["mass"],
        ws["rval"],
        ws["ridx"],
        ws["cum"],
        ws["lse"],
        ws["ok"],
        target_logits,
        target_logits.stride(0),
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        row_mapping,
        logits_indices,
        positions,
        cu_num_logits,
        idx_mapping,
        temperature,
        seeds,
        vocab_size,
        K,
        nbB,
        BLOCK=BLOCK_B,
        HAS_DRAFT=True,
        num_warps=W_RES,
    )
    _ar_rej_verify_kernel[(num_reqs,)](
        out_sampled,
        out_sampled.stride(0),
        out_num_sampled,
        out_num_rejected,
        ws["mass"],
        ws["rval"],
        ws["ridx"],
        ws["cum"],
        ws["ok"],
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        row_mapping,
        input_ids,
        logits_indices,
        positions,
        cu_num_logits,
        idx_mapping,
        temperature,
        seeds,
        seq_lens,
        prefill_len,
        K,
        nbB,
        PAD_NB_B=pad_nb_b,
        PAD_K1=_next_pow2(K1),
        HAS_DRAFT=True,
        num_warps=W_VERIFY,
    )
    return out_sampled, out_num_sampled, out_num_rejected
