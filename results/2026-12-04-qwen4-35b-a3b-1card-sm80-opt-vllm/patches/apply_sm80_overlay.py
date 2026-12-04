#!/usr/bin/env python3
"""Clean, reproducible SM80 installer for Qwen4-35B-A3B on vLLM.

Restores clean stock files from qwen4_exp.orig & vllm_core.orig (or patches
in-place on a fresh container) and installs all SM80 kernels/hooks with
clean per-feature environment toggles for strict single-variable A/B testing.
"""
from __future__ import annotations

import glob
import os
import py_compile
import shutil
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.join(SCRIPT_DIR, "overlay")
DEFAULT_SITE = "/usr/local/lib/python3.14/dist-packages"


HUMMING_HELPER_BLOCK = """
import glob as _sm80_glob
import hashlib as _sm80_hashlib
import json as _sm80_json
import os as _sm80_os
from vllm.platforms import current_platform as _sm80_platform

_NVFP4_PREPACK_LAYOUT = ((15, 8, 7, 6), (12, 5, 4, 3), (9, 2, 1, 0), (14, 11, 10, 13))


def _install_sm80_humming_includes(patch_inc: str) -> None:
    from humming.jit import compiler as _hcomp
    comp = _hcomp.Compiler
    if getattr(comp, "_qwen4_sm80_inc_patched", False):
        return
    orig_inc = comp.include_dirs
    orig_mt = comp.cuh_last_update_time

    @staticmethod
    def _patched_inc():
        return [patch_inc] + orig_inc()

    @staticmethod
    def _patched_mt():
        data = _sm80_json.loads(orig_mt())
        for fn in sorted(_sm80_glob.glob(f"{patch_inc}/**/*.cuh", recursive=True)):
            with open(fn, "rb") as fp:
                digest = _sm80_hashlib.sha256(fp.read()).hexdigest()[:16]
            data["qwen4_sm80:" + _sm80_os.path.relpath(fn, patch_inc)] = digest
        return _sm80_json.dumps(data, ensure_ascii=False)

    comp.include_dirs = _patched_inc
    comp.cuh_last_update_time = _patched_mt
    comp._qwen4_sm80_inc_patched = True


def _nvfp4_prepack_words(weight: torch.Tensor) -> torch.Tensor:
    assert weight.dtype == torch.int32, weight.dtype
    flat = weight.detach().reshape(-1)
    out = torch.zeros_like(flat)
    for r in range(8):
        nib = (flat >> (4 * r)) & 0xF
        s = (nib >> 3) & 1
        e2 = (nib >> 2) & 1
        e1 = (nib >> 1) & 1
        m = nib & 1
        p_s, p_e2, p_e1, p_m = _NVFP4_PREPACK_LAYOUT[r & 3]
        b = 16 * (r >> 2)
        out |= (
            (s << (p_s + b)) | (e2 << (p_e2 + b)) | (e1 << (p_e1 + b)) | (m << (p_m + b))
        ).to(torch.int32)
    return out.view_as(weight)
if _sm80_os.environ.get("QWEN4_SM80_HUMMING_PREPACK", "1") == "1":
    try:
        _install_sm80_humming_includes(_sm80_os.path.abspath(_sm80_os.path.join(_sm80_os.path.dirname(__file__), "../../../../../models/qwen4_exp/humming_include")))
    except Exception:
        pass
"""


FUSED_HUMMING_TUNING_BLOCK = """
def _apply_sm80_humming_tuning(expert_obj) -> None:
    import os as _os
    if not current_platform.is_device_capability(80):
        return
    no_sk = _os.environ.get("QWEN4_SM80_HUMMING_NO_STREAMK", "0") == "1"
    use_tiles = _os.environ.get("QWEN4_SM80_HUMMING_TILES") == "1"
    if no_sk or use_tiles:
        for tlist in (expert_obj.w13_tuning_config, expert_obj.w2_tuning_config):
            for _, _, kcfg in tlist:
                kcfg["use_stream_k"] = False
    if not use_tiles:
        return
    w13_cfg = expert_obj.humming_configs["w13"]
    if "float4" not in str(getattr(w13_cfg, "b_dtype", "")).lower():
        return
    sm_count = num_compute_units()
    evict_flag = _os.environ.get("QWEN4_SM80_HUMMING_EVICT", "1") == "1"

    def _mk_cfg(b_sh, w_sh, stg, cta, evict=False):
        return {
            "block_shape": b_sh,
            "warp_shape": w_sh,
            "use_stream_k": False,
            "use_f16_accum": False,
            "num_sms": sm_count,
            "num_stages": stg,
            "num_ctas_per_sm": cta,
            "output_chunk_rows": 0,
            "use_pdl": False,
            "evict_weights_first": evict and evict_flag,
            "mma_type": "mma",
            "use_tma_a": False,
            "use_tma_c": False,
            "use_tma_as": False,
            "use_tma_as2": False,
        }

    c_prefill_hi = _mk_cfg([64, 256, 64], [32, 64, 64], 4, 1, evict=False)
    c_pf4k = _mk_cfg([128, 256, 64], [64, 64, 64], 2, 1, evict=False)
    c_m48_w13 = _mk_cfg([8, 256, 128], [8, 64, 64], 4, 2, evict=True)
    c_m48_w2 = _mk_cfg([8, 256, 128], [8, 64, 64], 4, 2, evict=False)
    c_pf512 = _mk_cfg([32, 256, 64], [32, 64, 64], 4, 2, evict=False)

    tiny_w13 = [x for x in expert_obj.w13_tuning_config if 0 < x[1] <= 16]
    tiny_w2 = [x for x in expert_obj.w2_tuning_config if 0 < x[1] <= 16]
    for _, _, kcfg in tiny_w13 + tiny_w2:
        kcfg["use_stream_k"] = False
        if evict_flag:
            kcfg["evict_weights_first"] = True

    expert_obj.w13_tuning_config = tiny_w13 + [
        [16, 256, _mk_cfg([8, 128, 64], [8, 32, 64], 5, 3, evict=True)],
        [256, 912, c_m48_w13],
        [912, 2048, _mk_cfg([16, 128, 64], [16, 32, 64], 5, 2, evict=False)],
        [2048, 8192, c_pf512],
        [8192, 16384, c_prefill_hi],
        [16384, 1 << 30, c_pf4k],
    ]
    expert_obj.w2_tuning_config = tiny_w2 + [
        [16, 256, _mk_cfg([8, 128, 128], [8, 64, 64], 3, 3, evict=True)],
        [256, 912, c_m48_w2],
        [912, 2048, _mk_cfg([16, 128, 64], [16, 32, 64], 5, 2, evict=False)],
        [2048, 8192, c_pf512],
        [8192, 16384, c_prefill_hi],
        [16384, 1 << 30, c_pf4k],
    ]
"""


def replace_once(src: str, target: str, repl: str, label: str) -> str:
    assert target in src, f"Missing target for {label}"
    assert src.count(target) == 1, f"Ambiguous target for {label} ({src.count(target)})"
    return src.replace(target, repl, 1)


def install(site_root: str, dry_run: bool = False) -> None:
    qwen_dst = os.path.join(site_root, "vllm/models/qwen4_exp")
    hum_util_dst = os.path.join(site_root, "vllm/model_executor/layers/quantization/utils/humming")
    fmoe_dst = os.path.join(site_root, "vllm/model_executor/layers/fused_moe/experts")
    spec_dst = os.path.join(site_root, "vllm/v1/worker/gpu/spec_decode")

    backup_root = os.path.join(site_root, ".qwen4_sm80_orig")
    if not os.path.exists(backup_root):
        os.makedirs(backup_root, exist_ok=True)
        shutil.copytree(qwen_dst, os.path.join(backup_root, "qwen4_exp"))
        shutil.copy2(f"{hum_util_dst}/moe.py", os.path.join(backup_root, "humming_moe.py"))
        shutil.copy2(f"{fmoe_dst}/fused_humming_moe.py", os.path.join(backup_root, "fused_humming_moe.py"))
        shutil.copy2(f"{spec_dst}/rejection_sampler.py", os.path.join(backup_root, "rejection_sampler.py"))
    else:
        shutil.rmtree(qwen_dst, ignore_errors=True)
        shutil.copytree(os.path.join(backup_root, "qwen4_exp"), qwen_dst)
        shutil.copy2(os.path.join(backup_root, "humming_moe.py"), f"{hum_util_dst}/moe.py")
        shutil.copy2(os.path.join(backup_root, "fused_humming_moe.py"), f"{fmoe_dst}/fused_humming_moe.py")
        shutil.copy2(os.path.join(backup_root, "rejection_sampler.py"), f"{spec_dst}/rejection_sampler.py")

    # 1. Install Humming .cuh overrides + C++ rejection sampler + ll_gemm_sm80
    inc_dst = os.path.join(qwen_dst, "humming_include")
    shutil.rmtree(inc_dst, ignore_errors=True)
    shutil.copytree(os.path.join(PKG_DIR, "humming_include"), inc_dst)

    for fn in ("sm80_qwen4_rej.cu", "sm80_qwen4_ops.py", "sm80_rejection.py", "ar_spec_rej.py"):
        shutil.copy2(os.path.join(PKG_DIR, fn), os.path.join(qwen_dst, fn))

    so_src = os.path.join(PKG_DIR, "libsm80_qwen4_rej.so")
    so_dst = os.path.join(qwen_dst, "libsm80_qwen4_rej.so")
    if os.path.isfile(so_src):
        shutil.copy2(so_src, so_dst)
    elif not dry_run and os.environ.get("SKIP_NVCC") != "1":
        subprocess.check_call([
            "nvcc", "-O3", "-arch=sm_80", "--shared", "-Xcompiler", "-fPIC",
            os.path.join(qwen_dst, "sm80_qwen4_rej.cu"), "-o", so_dst,
        ])

    shutil.copy2(os.path.join(PKG_DIR, "ll_gemm_sm80.py"), os.path.join(qwen_dst, "nvidia/ops/ll_gemm_sm80.py"))

    # 2. Patch utils/humming/moe.py
    hmoe_path = os.path.join(hum_util_dst, "moe.py")
    s = open(hmoe_path).read()
    s = replace_once(
        s,
        "logger = init_logger(__name__)\n",
        "logger = init_logger(__name__)\n" + HUMMING_HELPER_BLOCK + "\n",
        "humming/moe.py helper block",
    )
    inc_runtime_path = os.path.join(site_root, "vllm/models/qwen4_exp/humming_include")
    s = replace_once(
        s,
        "    config, tensors = prepare_and_transform_humming_tensors(\n",
        f"""    _use_sm80_prepack = (
        _sm80_os.environ.get("QWEN4_SM80_HUMMING_PREPACK", "1") == "1"
        and _sm80_platform.is_device_capability(80)
    )
    if _use_sm80_prepack:
        _install_sm80_humming_includes({inc_runtime_path!r})
    config, tensors = prepare_and_transform_humming_tensors(
""",
        "humming/moe.py prepack include hook",
    )
    s = replace_once(
        s,
        "    _replace_layer_parameters(layer, sublayer_name, tensors)\n",
        """    if (
        _use_sm80_prepack
        and "float4" in str(weight_schema.b_dtype).lower()
        and (input_schema.a_dtype is None or input_schema.a_dtype.num_bits == 16)
        and getattr(config, "interleave_mode", 3) == 3
    ):
        tensors["weight"] = _nvfp4_prepack_words(tensors["weight"]).contiguous()
    _replace_layer_parameters(layer, sublayer_name, tensors)
""",
        "humming/moe.py weight prepack",
    )
    open(hmoe_path, "w").write(s)

    # 3. Patch fused_humming_moe.py
    fmoe_path = os.path.join(fmoe_dst, "fused_humming_moe.py")
    s = open(fmoe_path).read()
    s = replace_once(
        s,
        "logger = init_logger(__name__)\n",
        "logger = init_logger(__name__)\n" + FUSED_HUMMING_TUNING_BLOCK + "\n",
        "fused_humming_moe.py tuning helper",
    )
    s = replace_once(
        s,
        "        self.compute_config_str = json.dumps(self.compute_config)\n",
        "        _apply_sm80_humming_tuning(self)\n        self.compute_config_str = json.dumps(self.compute_config)\n",
        "fused_humming_moe.py tuning hook",
    )
    open(fmoe_path, "w").write(s)

    # 4. Patch rejection_sampler.py
    rej_path = os.path.join(spec_dst, "rejection_sampler.py")
    s = open(rej_path).read()
    s += """

import os as _qwen4_sm80_os
if _qwen4_sm80_os.environ.get("QWEN4_SM80_CPP_REJ") == "1":
    from vllm.models.qwen4_exp.sm80_rejection import install_sm80_rejection_fastpath
    install_sm80_rejection_fastpath()
"""
    open(rej_path, "w").write(s)

    # 5. Patch qwen4_exp/nvidia/low_latency_gemm.py
    ll_path = os.path.join(qwen_dst, "nvidia/low_latency_gemm.py")
    s = open(ll_path).read()
    s = replace_once(
        s,
        "import torch\n",
        """import functools
import os
import torch
from .ops.ll_gemm_sm80 import sm80_bf16_ll_gemm, use_sm80_bf16_ll_gemm


@functools.cache
def _sm80_allowed_shapes() -> dict[tuple[int, int], int] | None:
    spec = os.environ.get("QWEN4_SM80_LL_SHAPES", "all").strip()
    if not spec or spec == "all":
        return None
    out: dict[tuple[int, int], int] = {}
    for item in spec.split(";"):
        item = item.strip()
        if not item:
            continue
        nk, max_m = item.split(":") if ":" in item else (item, "16")
        n_str, k_str = nk.split(",")
        out[(int(n_str), int(k_str))] = int(max_m)
    return out
""",
        "low_latency_gemm.py imports",
    )
    s = replace_once(
        s,
        "def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:\n",
        """def _qwen4_exp_low_latency_gemm(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    if (
        os.environ.get("QWEN4_SM80_LL_GEMM") == "1"
        and current_platform.is_device_capability(80)
        and use_sm80_bf16_ll_gemm(x, weight)
    ):
        allowed = _sm80_allowed_shapes()
        if allowed is None:
            return sm80_bf16_ll_gemm(x, weight)
        max_m = allowed.get((weight.shape[0], weight.shape[1]), 0)
        if 0 < x.shape[0] <= max_m:
            return sm80_bf16_ll_gemm(x, weight)
""",
        "low_latency_gemm.py op dispatch",
    )
    s = replace_once(
        s,
        """def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
""",
        """def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    if (
        dtype == torch.bfloat16
        and os.environ.get("QWEN4_SM80_LL_GEMM") == "1"
        and current_platform.is_device_capability(80)
    ):
        allowed = _sm80_allowed_shapes()
        for child in module.modules():
            is_linear = (
                isinstance(child, LinearBase)
                and type(child.quant_method) is UnquantizedLinearMethod
            )
            is_head = (
                isinstance(child, ParallelLMHead)
                and type(child.quant_method) is UnquantizedEmbeddingMethod
            )
            if not (is_linear or is_head):
                continue
            weight = getattr(child, "weight", None)
            if weight is None or weight.dim() != 2:
                continue
            if allowed is not None and (weight.shape[0], weight.shape[1]) not in allowed:
                continue
            if is_linear:
                child.quant_method = Qwen4ExpLowLatencyLinearMethod()
            else:
                child.quant_method = Qwen4ExpLowLatencyEmbeddingMethod()
        return
""",
        "low_latency_gemm.py enable",
    )
    open(ll_path, "w").write(s)

    # 6. Patch qwen4_exp/nvidia/hyperconnection.py
    hc_path = os.path.join(qwen_dst, "nvidia/hyperconnection.py")
    s = open(hc_path).read()
    s = replace_once(
        s,
        "import torch\n",
        "import os\nimport torch\n",
        "hyperconnection.py import os",
    )
    s = replace_once(
        s,
        """        if self._use_hc_up_gate_mix_small_m and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
        ):""",
        """        if self._use_hc_up_gate_mix_small_m and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
            or (
                current_platform.is_device_capability(80)
                and os.environ.get("QWEN4_SM80_HC_SMALLM") == "1"
            )
        ):""",
        "hyperconnection.py warmup",
    )
    s = replace_once(
        s,
        """        if not lora and sm90:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 16:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            # #66791 built the Triton kernel for long prefill.
            if self._use_hc_up_gate_mix_triton and num_tokens >= 512:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)""",
        """        sm80 = current_platform.is_device_capability(80)
        if not lora and (sm90 or sm80):
            if (
                self._use_hc_up_gate_mix_small_m
                and num_tokens <= 16
                and (sm90 or os.environ.get("QWEN4_SM80_HC_SMALLM") == "1")
            ):
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            # #66791 built the Triton kernel for long prefill.
            if (
                self._use_hc_up_gate_mix_triton
                and num_tokens >= 512
                and (sm90 or os.environ.get("QWEN4_SM80_HC_TRITON") == "1")
            ):
                return hc_up_gate_mix_triton(lowrank, xn, w_up)""",
        "hyperconnection.py dispatch",
    )
    open(hc_path, "w").write(s)

    # 7. Patch qwen4_exp/nvidia/ops/qsa.py
    qsa_path = os.path.join(qwen_dst, "nvidia/ops/qsa.py")
    s = open(qsa_path).read()
    s = replace_once(
        s,
        "import torch\n",
        "import os\nimport torch\n",
        "qsa.py import os",
    )
    s = replace_once(
        s,
        """    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4""",
        """    elif (
        _is_sm80()
        and not is_fp8
        and base_programs <= 32
        and os.environ.get("QWEN4_SM80_QSA_SPLITS", "").strip()
    ):
        BLOCK_N, target_splits, num_warps = (
            64,
            int(os.environ["QWEN4_SM80_QSA_SPLITS"]),
            2,
        )
    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4""",
        "qsa.py sm80 splits",
    )
    open(qsa_path, "w").write(s)

    # 8. Patch qwen4_exp/nvidia/ngram_embedding.py
    ng_path = os.path.join(qwen_dst, "nvidia/ngram_embedding.py")
    s = open(ng_path).read()
    s = replace_once(
        s,
        "import torch\n",
        "import os\nimport torch\n",
        "ngram_embedding.py import os",
    )
    s = replace_once(
        s,
        """        if (
            issubclass(embedding_cls, Qwen4ExpPLEPinnedHostEmbedding)
            and not is_uva_available()
        ):""",
        """        if issubclass(embedding_cls, Qwen4ExpPLEPinnedHostEmbedding) and (
            not is_uva_available()
            or os.environ.get("QWEN4_SM80_PLE_PAGEABLE") == "1"
        ):""",
        "ngram_embedding.py pageable host PLE",
    )
    open(ng_path, "w").write(s)

    # Compile-check all modified/added Python files
    to_check = [
        hmoe_path,
        fmoe_path,
        rej_path,
        ll_path,
        hc_path,
        qsa_path,
        ng_path,
        os.path.join(qwen_dst, "nvidia/ops/ll_gemm_sm80.py"),
        os.path.join(qwen_dst, "sm80_qwen4_ops.py"),
        os.path.join(qwen_dst, "sm80_rejection.py"),
        os.path.join(qwen_dst, "ar_spec_rej.py"),
    ]
    for fpath in to_check:
        py_compile.compile(fpath, doraise=True)
    print(f"SM80_INSTALL_OK (site_root={site_root}, files_checked={len(to_check)})")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--dry-dest":
        install(sys.argv[2], dry_run=True)
    else:
        install(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SITE, dry_run=False)
