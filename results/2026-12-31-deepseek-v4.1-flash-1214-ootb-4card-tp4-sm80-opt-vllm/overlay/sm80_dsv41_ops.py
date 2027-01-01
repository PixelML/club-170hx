import os
"""SM80 (Ampere / CMP 170HX) Triton + PyTorch replacements for the 3 compiled
vllm._C / vllm._C_cache_ops kernels missing sm_80 cubins in inkling-2-mini."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _f32_to_e4m3fn_u8(x):
    """Exact nearest-even FP32 -> E4M3fn uint8 encoding for x in [-448, 448]."""
    bits = x.to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    abs_x = tl.abs(x)
    abits = abs_x.to(tl.uint32, bitcast=True)
    round_bias = 0x7FFFF + ((abits >> 20) & 1)
    normal_code = ((abits + round_bias) >> 20) - ((127 - 7) << 3)
    magic = 12582912.0  # 1.5 * 2^23 -> bits 0x4B400000
    sub_code = (abs_x * 512.0 + magic).to(tl.uint32, bitcast=True) - 0x4B400000
    code = tl.where(abs_x >= 0.015625, normal_code, sub_code) | sign
    return code.to(tl.uint8)


@triton.jit
def _sm80_q_rope_kv_mxfp8_insert_kernel(
    q_ptr,
    q_out_ptr,
    kv_ptr,
    swa_cache_ptr,
    slot_ptr,
    pos_ptr,
    cos_sin_ptr,
    num_tokens,
    num_kv_tokens,
    q_row_stride,
    q_out_row_stride,
    kv_row_stride,
    cos_stride,
    cache_block_stride,
    H_IN: tl.constexpr,
    H_OUT: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    APPLY_Q_ROPE: tl.constexpr,
    COPY_NOPE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    if t >= num_tokens:
        return
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cs = cos_sin_ptr + pos * cos_stride.to(tl.int64)
    pair = tl.arange(0, 32)
    c = tl.load(cs + pair).to(tl.float32)
    s = tl.load(cs + 32 + pair).to(tl.float32)

    if h < H_OUT:
        q_dst = q_out_ptr + t * q_out_row_stride.to(tl.int64) + h * 512
        if h >= H_IN:
            d = tl.arange(0, 512)
            tl.store(q_dst + d, tl.zeros((512,), dtype=tl.bfloat16))
        else:
            q_src = q_ptr + t * q_row_stride.to(tl.int64) + h * 512
            if COPY_NOPE:
                d = tl.arange(0, 512)
                vals = tl.load(q_src + d)
                tl.store(q_dst + d, vals, mask=d < 448)
            if APPLY_Q_ROPE:
                e_off = 448 + pair * 2
                o_off = 448 + pair * 2 + 1
                qe = tl.load(q_src + e_off).to(tl.float32)
                qo = tl.load(q_src + o_off).to(tl.float32)
                ne = qe * c - qo * s
                no = qo * c + qe * s
                tl.store(q_dst + e_off, ne.to(tl.bfloat16))
                tl.store(q_dst + o_off, no.to(tl.bfloat16))
            elif COPY_NOPE:
                d_r = 448 + tl.arange(0, 64)
                tl.store(q_dst + d_r, tl.load(q_src + d_r))
    else:
        if t >= num_kv_tokens:
            return
        slot = tl.load(slot_ptr + t).to(tl.int64)
        if slot < 0:
            return
        d = tl.arange(0, 512)
        kv_vals = tl.load(kv_ptr + t * kv_row_stride.to(tl.int64) + d).to(tl.float32)
        even, odd = tl.split(tl.reshape(kv_vals, (256, 2)))
        p256 = tl.arange(0, 256) - 224
        c256 = tl.load(
            cs + tl.maximum(p256, 0), mask=p256 >= 0, other=1.0
        ).to(tl.float32)
        s256 = tl.load(
            cs + 32 + tl.maximum(p256, 0), mask=p256 >= 0, other=0.0
        ).to(tl.float32)
        rotated = tl.interleave(even * c256 - odd * s256, odd * c256 + even * s256)

        quant = tl.reshape(rotated, (16, 32))
        amax = tl.maximum(tl.max(tl.abs(quant), 1), 1e-4)
        exponent = tl.ceil(tl.log2(amax * (1.0 / 448.0)))
        scaled = tl.clamp(
            quant * tl.reshape(tl.exp2(-exponent), (16, 1)), -448.0, 448.0
        )
        fp8_u8 = _f32_to_e4m3fn_u8(tl.reshape(scaled, (512,)))

        page = swa_cache_ptr + (slot // CACHE_BLOCK_SIZE) * cache_block_stride.to(tl.int64)
        row_ptr = page + (slot % CACHE_BLOCK_SIZE) * 528
        tl.store(row_ptr + d, fp8_u8)
        enc = tl.minimum(tl.maximum(exponent + 127.0, 0.0), 255.0).to(tl.uint8)
        tl.store(row_ptr + 512 + tl.arange(0, 16), enc)


def sm80_fused_qnorm_rope_kv_mxfp8_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    swa_kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    pad_to: int,
    eps: float,
    block_size: int,
    apply_q_norm: bool,
    kv_mxfp8: bool,
    apply_q_rope: bool,
    is_q_interleaved: bool,
) -> torch.Tensor:
    assert not apply_q_norm and kv_mxfp8 and not is_q_interleaved
    num_tokens = q.shape[0]
    h_in = q.shape[1]
    h_out = h_in if pad_to == 0 else pad_to
    if num_tokens == 0:
        if pad_to > h_in:
            return q.new_empty((0, pad_to, q.shape[2]))
        return q
    if not q.is_contiguous():
        q = q.contiguous()
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    if pad_to > h_in:
        q_out = q.new_empty((num_tokens, pad_to, q.shape[2]))
        copy_nope = True
    else:
        q_out = q
        copy_nope = False
    num_kv_tokens = slot_mapping.shape[0]
    grid_h = (0 if pad_to == 0 else h_out) + (1 if num_kv_tokens > 0 else 0)
    if grid_h == 0:
        return q_out
    _sm80_q_rope_kv_mxfp8_insert_kernel[(num_tokens, grid_h)](
        q,
        q_out,
        kv,
        swa_kv_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        num_tokens,
        num_kv_tokens,
        q.stride(0),
        q_out.stride(0),
        kv.stride(0),
        cos_sin_cache.stride(0),
        swa_kv_cache.stride(0),
        H_IN=h_in,
        H_OUT=0 if pad_to == 0 else h_out,
        CACHE_BLOCK_SIZE=block_size,
        APPLY_Q_ROPE=apply_q_rope,
        COPY_NOPE=copy_nope,
        num_warps=4,
        launch_pdl=False,
    )
    return q_out


def sm80_fused_kv_rope_mxfp8_insert(
    kv: torch.Tensor,
    swa_kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    block_size: int,
) -> None:
    num_kv_tokens = slot_mapping.shape[0]
    if num_kv_tokens == 0:
        return
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    _sm80_q_rope_kv_mxfp8_insert_kernel[(num_kv_tokens, 1)](
        kv,
        kv,
        kv,
        swa_kv_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        num_kv_tokens,
        num_kv_tokens,
        kv.stride(0),
        kv.stride(0),
        kv.stride(0),
        cos_sin_cache.stride(0),
        swa_kv_cache.stride(0),
        H_IN=0,
        H_OUT=0,
        CACHE_BLOCK_SIZE=block_size,
        APPLY_Q_ROPE=False,
        COPY_NOPE=False,
        num_warps=4,
        launch_pdl=False,
    )


@triton.jit
def _sm80_cp_gather_indexer_k_kernel(
    kv_cache_ptr,
    dst_k_ptr,
    dst_scale_ptr,
    block_table_ptr,
    cu_seq_lens_ptr,
    num_seqs,
    block_size,
    bt_stride,
    kv_block_stride,
    dst_k_stride,
    dst_scale_stride,
    VAL_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    tid = tl.program_id(0)
    total = tl.load(cu_seq_lens_ptr + num_seqs)
    if tid >= total:
        return
    lo = 0
    hi = num_seqs
    for _ in range(16):
        mid = (lo + hi) >> 1
        if lo + 1 < hi:
            v = tl.load(cu_seq_lens_ptr + mid)
            lo = tl.where(v <= tid, mid, lo)
            hi = tl.where(v <= tid, hi, mid)
    seq_start = tl.load(cu_seq_lens_ptr + lo)
    tok_in_seq = tid - seq_start
    blk_idx = tok_in_seq // block_size
    blk_off = tok_in_seq % block_size
    phys_blk = tl.load(block_table_ptr + lo * bt_stride + blk_idx).to(tl.int64)
    if phys_blk < 0:
        return
    page = kv_cache_ptr + phys_blk * kv_block_stride.to(tl.int64)
    vo = tl.arange(0, VAL_BYTES)
    so = tl.arange(0, SCALE_BYTES)
    vals = tl.load(page + blk_off * VAL_BYTES + vo)
    scales = tl.load(page + block_size * VAL_BYTES + blk_off * SCALE_BYTES + so)
    tl.store(dst_k_ptr + tid.to(tl.int64) * dst_k_stride.to(tl.int64) + vo, vals)
    tl.store(
        dst_scale_ptr + tid.to(tl.int64) * dst_scale_stride.to(tl.int64) + so, scales
    )


def sm80_cp_gather_indexer_k_quant_cache(
    kv_cache: torch.Tensor,
    dst_k: torch.Tensor,
    dst_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
) -> None:
    num_tokens = dst_k.shape[0]
    num_seqs = cu_seq_lens.shape[0] - 1
    if num_tokens == 0 or num_seqs <= 0:
        return
    block_size = kv_cache.shape[1]
    dst_k_u8 = dst_k.view(torch.uint8)
    dst_scale_u8 = dst_scale.view(torch.uint8)
    val_bytes = dst_k_u8.shape[-1]
    scale_bytes = dst_scale_u8.shape[-1]
    _sm80_cp_gather_indexer_k_kernel[(num_tokens,)](
        kv_cache,
        dst_k_u8,
        dst_scale_u8,
        block_table,
        cu_seq_lens,
        num_seqs,
        block_size,
        block_table.stride(0),
        kv_cache.stride(0),
        dst_k_u8.stride(0),
        dst_scale_u8.stride(0),
        VAL_BYTES=val_bytes,
        SCALE_BYTES=scale_bytes,
        launch_pdl=False,
    )


def sm80_top_k_per_row_prefill(
    logits: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    raw_topk_indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    topk_tokens: int,
) -> None:
    if num_rows == 0:
        return
    if (
        os.environ.get("VLLM_SM80_FAST_OPS", "0") == "1"
        and stride1 == 1
        and logits.dtype == torch.float32
        and logits.stride(0) % 4 == 0
        and logits.data_ptr() % 16 == 0
        and raw_topk_indices.stride(1) == 1
    ):
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.topk import (
            decode_topk,
        )

        decode_topk(
            logits[:num_rows],
            cu_seqlen_ke[:num_rows].to(torch.int32).contiguous(),
            raw_topk_indices[:num_rows, :topk_tokens],
        )
        return
    scores = logits[:num_rows]
    width = scores.shape[1]
    ks = cu_seqlen_ks[:num_rows].to(torch.int32).unsqueeze(1)
    ke = cu_seqlen_ke[:num_rows].to(torch.int32).unsqueeze(1)
    row_lens = (ke - ks).clamp(min=0)
    cols = torch.arange(width, device=scores.device, dtype=torch.int32).unsqueeze(0)
    valid = (cols >= ks) & (cols < ke)
    out = raw_topk_indices[:num_rows, :topk_tokens]
    k_eff = min(topk_tokens, width)
    if k_eff == 0:
        out.fill_(-1)
        return
    masked = torch.where(
        valid, scores, torch.tensor(float("-inf"), device=scores.device, dtype=scores.dtype)
    )
    _, idx = torch.topk(masked, k_eff, dim=1, largest=True, sorted=False)
    idx_i32 = idx.to(torch.int32)
    k_cols = torch.arange(k_eff, device=scores.device, dtype=torch.int32).unsqueeze(0)
    valid_pick = (k_cols < row_lens) & (idx_i32 >= ks) & (idx_i32 < ke)
    out[:, :k_eff] = torch.where(
        valid_pick, idx_i32 - ks, torch.tensor(-1, device=scores.device, dtype=torch.int32)
    )
    if k_eff < topk_tokens:
        out[:, k_eff:].fill_(-1)


def sm80_top_k_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    raw_topk_indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    topk_tokens: int,
) -> None:
    if num_rows == 0:
        return
    req_lens = seq_lens.to(torch.int32)
    if next_n > 1:
        row_lens = req_lens.repeat_interleave(next_n)[:num_rows]
    else:
        row_lens = req_lens[:num_rows]
    zeros = torch.zeros_like(row_lens)
    sm80_top_k_per_row_prefill(
        logits, zeros, row_lens, raw_topk_indices, num_rows, stride0, stride1, topk_tokens
    )


@triton.jit
def _sm80_topk_softplus_sqrt_kernel(
    gating_output_ptr,
    gating_stride,
    bias_ptr,
    is_padding_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    routed_scaling_factor,
    input_ids_ptr,
    bias_vl_ptr,
    image_sentinel_lo,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    HAS_VL: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    row = tl.program_id(0)
    expert_offsets = tl.arange(0, BLOCK_N)
    expert_mask = expert_offsets < NUM_EXPERTS

    if HAS_BIAS:
        bias = tl.load(bias_ptr + expert_offsets, mask=expert_mask, other=0.0).to(tl.float32)
    else:
        bias = tl.zeros([BLOCK_N], dtype=tl.float32)

    if HAS_VL:
        token_id = tl.load(input_ids_ptr + row).to(tl.int64)
        bias_vl = tl.load(bias_vl_ptr + expert_offsets, mask=expert_mask, other=0.0).to(tl.float32)
        is_image = (token_id >= image_sentinel_lo) & (token_id < image_sentinel_lo + 5)
        bias = tl.where(is_image, bias_vl, bias)

    logits = tl.load(
        gating_output_ptr + row * gating_stride + expert_offsets,
        mask=expert_mask,
        other=0.0,
    ).to(tl.float32)
    weights = tl.sqrt(tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(logits))))
    current = tl.where(expert_mask, weights + bias, -float("inf"))
    current = tl.where(current == current, current, -1e30)

    topk_offsets = tl.arange(0, TOPK_PAD)
    selected_weights = tl.zeros([TOPK_PAD], dtype=tl.float32)
    selected_ids = tl.zeros([TOPK_PAD], dtype=tl.int32)
    for slot in tl.static_range(TOPK):
        max_value = tl.max(current, axis=0)
        candidate = tl.where(current == max_value, expert_offsets, NUM_EXPERTS)
        expert_id = tl.min(candidate, axis=0).to(tl.int32)
        selected_weight = tl.sum(tl.where(expert_offsets == expert_id, weights, 0.0), axis=0)
        is_slot = topk_offsets == slot
        selected_weights = tl.where(is_slot, selected_weight, selected_weights)
        selected_ids = tl.where(is_slot, expert_id, selected_ids)
        current = tl.where(expert_offsets == expert_id, -float("inf"), current)

    if RENORMALIZE:
        weight_sum = tl.sum(selected_weights, axis=0)
        selected_weights = selected_weights / tl.where(weight_sum > 0.0, weight_sum, 1.0)
    selected_weights *= routed_scaling_factor

    if HAS_PADDING:
        is_pad = tl.load(is_padding_ptr + row).to(tl.int1)
        selected_weights = tl.where(is_pad, 0.0, selected_weights)
        selected_ids = tl.where(is_pad, -1, selected_ids)

    output_mask = topk_offsets < TOPK
    output_offsets = row * TOPK + topk_offsets
    tl.store(topk_weights_ptr + output_offsets, selected_weights, mask=output_mask)
    tl.store(topk_ids_ptr + output_offsets, selected_ids.to(topk_ids_ptr.dtype.element_ty), mask=output_mask)


def sm80_topk_hash_softplus_sqrt(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    input_tokens: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None,
    is_padding: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> None:
    """SM80 Triton replacement for torch.ops._moe_C.topk_softplus_sqrt (no sm_80 cubin)."""
    num_tokens, num_experts = gating_output.shape
    topk = topk_indices.shape[1]
    if num_tokens == 0:
        return
    if hash_indices_table is None and topk <= 16 and num_experts <= 1024:
        has_bias = e_score_correction_bias is not None
        has_pad = is_padding is not None
        has_vl = bias_vl is not None and image_sentinel_lo > 0 and input_tokens is not None
        dummy = gating_output
        topk_pad = 1
        while topk_pad < topk:
            topk_pad *= 2
        topk_pad = max(topk_pad, 4)
        block_n = triton.next_power_of_2(num_experts)
        _sm80_topk_softplus_sqrt_kernel[(num_tokens,)](
            gating_output,
            gating_output.stride(0),
            e_score_correction_bias if has_bias else dummy,
            is_padding if has_pad else dummy,
            topk_weights,
            topk_indices,
            float(routed_scaling_factor),
            input_tokens if has_vl else dummy,
            bias_vl if has_vl else dummy,
            int(image_sentinel_lo),
            NUM_EXPERTS=num_experts,
            TOPK=topk,
            TOPK_PAD=topk_pad,
            BLOCK_N=block_n,
            HAS_BIAS=has_bias,
            HAS_PADDING=has_pad,
            HAS_VL=has_vl,
            RENORMALIZE=bool(renormalize),
            num_warps=1,
        )
        return
    # General PyTorch fallback (handles hash_indices_table if ever used)
    logits = gating_output.float()
    weights = torch.sqrt(torch.where(logits > 20.0, logits, torch.log1p(torch.exp(logits.clamp(max=20.0)))))
    scores = weights + e_score_correction_bias.float().unsqueeze(0) if e_score_correction_bias is not None else weights
    if bias_vl is not None and image_sentinel_lo > 0 and input_tokens is not None:
        is_img = (input_tokens >= image_sentinel_lo) & (input_tokens < image_sentinel_lo + 5)
        scores = torch.where(is_img.unsqueeze(-1), weights + bias_vl.float().unsqueeze(0), scores)
    scores = torch.where(torch.isnan(scores), torch.full_like(scores, -1e30), scores)
    if hash_indices_table is not None and input_tokens is not None:
        ids = hash_indices_table[input_tokens.long()].to(topk_indices.dtype)
        w = torch.gather(weights, 1, ids.long())
    else:
        _, ids = torch.topk(scores, topk, dim=-1, largest=True, sorted=True)
        w = torch.gather(weights, 1, ids)
    if renormalize:
        s = w.sum(dim=-1, keepdim=True)
        w = w / torch.where(s > 0.0, s, torch.ones_like(s))
    w = w * float(routed_scaling_factor)
    if is_padding is not None:
        w = torch.where(is_padding.unsqueeze(-1), torch.zeros_like(w), w)
        ids = torch.where(is_padding.unsqueeze(-1), torch.full_like(ids, -1), ids)
    topk_weights.copy_(w.to(topk_weights.dtype))
    topk_indices.copy_(ids.to(topk_indices.dtype))
