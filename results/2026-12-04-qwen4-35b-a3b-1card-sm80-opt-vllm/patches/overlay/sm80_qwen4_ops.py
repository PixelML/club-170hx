# SPDX-License-Identifier: Apache-2.0
"""SM80 C++ one-call RejectionSampler ctypes wrapper for Qwen4-35B-A3B."""
from __future__ import annotations
import ctypes, os
import torch

_EXT_LIB: ctypes.CDLL | None = None

def _get_ext_lib() -> ctypes.CDLL | None:
    global _EXT_LIB
    if _EXT_LIB is not None:
        return _EXT_LIB
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsm80_qwen4_rej.so")
    if not os.path.isfile(so_path):
        return None
    lib = ctypes.CDLL(so_path)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    lib.launch_sm80_rejection_sampler_r8.argtypes = (
        [vp, i64]
        + [vp] * 17
        + [vp, i64, vp, i64, i64]
        + [vp] * 14
        + [i32] * 16
        + [vp]
    )
    lib.launch_sm80_rejection_sampler_r8.restype = None
    _EXT_LIB = lib
    return _EXT_LIB

def has_sm80_rejection_r8() -> bool:
    return _get_ext_lib() is not None

def _stream(dev: torch.device) -> int:
    return torch.cuda.current_stream(dev).cuda_stream


_REJ_R8_WS: dict[tuple[int, int], tuple[dict[str, torch.Tensor], tuple[int, ...]]] = {}


def _get_rej_r8_ws(
    dev: torch.device,
    st: int,
    num_logits: int,
    num_reqs: int,
    vocab_num_blocks: int,
    resample_num_blocks: int,
) -> tuple[int, ...]:
    key = (dev.index or 0, st)
    entry = _REJ_R8_WS.get(key)
    max_l = max(num_logits, 1536)
    max_r = max(num_reqs, 256)
    max_vb = max(vocab_num_blocks, 32)
    max_rb = max(resample_num_blocks, 256)
    if (
        entry is None
        or entry[0]["t_argmax"].shape[0] < num_logits
        or entry[0]["t_argmax"].shape[1] < vocab_num_blocks
        or entry[0]["r_argmax"].shape[0] < num_reqs
        or entry[0]["r_argmax"].shape[1] < resample_num_blocks
    ):
        ws = {
            "t_argmax": torch.empty((max_l, max_vb), dtype=torch.int64, device=dev),
            "t_max": torch.empty((max_l, max_vb), dtype=torch.float32, device=dev),
            "t_sumexp": torch.empty((max_l, max_vb), dtype=torch.float32, device=dev),
            "d_max": torch.empty((max_l, max_vb), dtype=torch.float32, device=dev),
            "d_sumexp": torch.empty((max_l, max_vb), dtype=torch.float32, device=dev),
            "cum_log_p": torch.empty((max_l,), dtype=torch.float32, device=dev),
            "res_mass": torch.empty((max_l, max_vb), dtype=torch.float32, device=dev),
            "rej_step": torch.empty((max_r,), dtype=torch.int32, device=dev),
            "t_rej_lse": torch.empty((max_r,), dtype=torch.float32, device=dev),
            "d_rej_lse": torch.empty((max_r,), dtype=torch.float32, device=dev),
            "r_argmax": torch.empty((max_r, max_rb), dtype=torch.int64, device=dev),
            "r_max": torch.empty((max_r, max_rb), dtype=torch.float32, device=dev),
            "r_cnt": torch.zeros((max_r,), dtype=torch.int32, device=dev),
            "draft_sampled": torch.empty((max_l,), dtype=torch.int32, device=dev),
            "pos": torch.empty((max_l,), dtype=torch.int64, device=dev),
        }
        ptrs = (
            ws["t_argmax"].data_ptr(),
            ws["t_max"].data_ptr(),
            ws["t_sumexp"].data_ptr(),
            ws["d_max"].data_ptr(),
            ws["d_sumexp"].data_ptr(),
            ws["cum_log_p"].data_ptr(),
            ws["res_mass"].data_ptr(),
            ws["rej_step"].data_ptr(),
            ws["t_rej_lse"].data_ptr(),
            ws["d_rej_lse"].data_ptr(),
            ws["r_argmax"].data_ptr(),
            ws["r_max"].data_ptr(),
            ws["r_cnt"].data_ptr(),
            ws["draft_sampled"].data_ptr(),
            ws["pos"].data_ptr(),
        )
        entry = (ws, ptrs)
        _REJ_R8_WS[key] = entry
    return entry[1]


def sm80_rejection_sample_r8(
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
    use_block_verification: bool = False,
    do_gather: bool = True,
    input_ids: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    logits_indices: torch.Tensor | None = None,
    prefill_len: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    draft_sampled: torch.Tensor | None = None,
    pos: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    ext = _EXT_LIB or _get_ext_lib()
    assert ext is not None
    dev = target_logits.device
    st = _stream(dev)
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape
    has_draft = draft_logits is not None
    draft_s0 = draft_logits.stride(0) if has_draft else 0
    draft_s1 = draft_logits.stride(1) if has_draft else 0
    if has_draft and draft_logits.shape[-1] < vocab_size:
        vocab_size = draft_logits.shape[-1]
    vocab_num_blocks = (vocab_size + 8191) >> 13
    resample_num_blocks = (vocab_size + 1023) >> 10
    (
        p_t_argmax,
        p_t_max,
        p_t_sumexp,
        p_d_max,
        p_d_sumexp,
        p_cum_log_p,
        p_res_mass,
        p_rej_step,
        p_t_rej_lse,
        p_d_rej_lse,
        p_r_argmax,
        p_r_max,
        p_r_cnt,
        p_ds,
        p_pos,
    ) = _get_rej_r8_ws(
        dev, st, num_logits, num_reqs, vocab_num_blocks, resample_num_blocks
    )
    cols = num_speculative_steps + 1
    out_sampled = torch.empty((num_reqs, cols), dtype=torch.int64, device=dev)
    out_num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=dev)
    out_num_rejected = (
        torch.empty((num_reqs,), dtype=torch.int32, device=dev) if do_gather else None
    )
    t_bf16 = 1 if target_logits.dtype is torch.bfloat16 else 0
    d_bf16 = 1 if (has_draft and draft_logits.dtype is torch.bfloat16) else 0
    ext.launch_sm80_rejection_sampler_r8(
        out_sampled.data_ptr(),
        cols,
        out_num_sampled.data_ptr(),
        0 if out_num_rejected is None else out_num_rejected.data_ptr(),
        p_t_argmax,
        p_t_max,
        p_t_sumexp,
        p_d_max,
        p_d_sumexp,
        p_cum_log_p,
        p_res_mass,
        p_rej_step,
        p_t_rej_lse,
        p_d_rej_lse,
        p_r_argmax,
        p_r_max,
        p_r_cnt,
        p_ds,
        p_pos,
        target_logits.data_ptr(),
        target_logits.stride(0),
        0 if draft_logits is None else draft_logits.data_ptr(),
        draft_s0,
        draft_s1,
        0 if row_mapping is None else row_mapping.data_ptr(),
        0 if draft_sampled is None else draft_sampled.data_ptr(),
        0 if pos is None else pos.data_ptr(),
        cu_num_logits.data_ptr(),
        idx_mapping.data_ptr(),
        expanded_idx_mapping.data_ptr(),
        expanded_local_pos.data_ptr(),
        temperature.data_ptr(),
        seeds.data_ptr(),
        0 if input_ids is None else input_ids.data_ptr(),
        0 if positions is None else positions.data_ptr(),
        0 if logits_indices is None else logits_indices.data_ptr(),
        0 if prefill_len is None else prefill_len.data_ptr(),
        0 if seq_lens is None else seq_lens.data_ptr(),
        num_reqs,
        num_logits,
        vocab_size,
        vocab_num_blocks,
        resample_num_blocks,
        t_bf16,
        d_bf16,
        1 if has_draft else 0,
        1 if use_block_verification else 0,
        1 if do_gather else 0,
        1 if idx_mapping.dtype is torch.int64 else 0,
        1 if expanded_idx_mapping.dtype is torch.int64 else 0,
        1 if (row_mapping is not None and row_mapping.dtype is torch.int64) else 0,
        1 if (input_ids is not None and input_ids.dtype is torch.int64) else 0,
        1 if (logits_indices is not None and logits_indices.dtype is torch.int64) else 0,
        1 if (draft_sampled is not None and draft_sampled.dtype is torch.int64) else 0,
        st,
    )
    return out_sampled, out_num_sampled, out_num_rejected
