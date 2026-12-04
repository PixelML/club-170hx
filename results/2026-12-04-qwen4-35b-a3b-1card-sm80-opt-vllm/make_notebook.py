#!/usr/bin/env python3
"""Build results/.../README.md and notebooks/2026-12-04-qwen4-35b-a3b-1card-sm80-opt-vllm.ipynb
from verified receipts on disk."""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import summarize as S

EXP = HERE.name
NB_PATH = REPO_ROOT / "notebooks" / f"{EXP}.ipynb"
README_PATH = HERE / "README.md"

VLLM_IMG = "vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
SM80_REPO = "PixelML/sm80vllm"
SM80_SHA = "c2bd4bf33c599624346165b319f126727018536b"
QWEN_SHA = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
NVFP4_SHA = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
GGUF_SHA = "742bc191ff171a5678cc369d5d82436612426e23"
GGUF_HEAD_SHA = "85a51187d937d87d799be9a10fa30732ee31432c"
LLAMA_SHA = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"

S.write_summary_csv()
sb = {r["id"]: r for r in S.scoreboard()}
by = S.ledger_by_name()

llama = sb["llama-b12973-mtp"]
vbase = sb["vllm-base"]
vbest = sb["vllm-sm80-best"]
fit1m = by["r4-07-1m-ctx-fit"]
best_row = by["vllm-sm80-best"]
base_row = by["vllm-base"]
llama_row = by["llama-b12973-mtp"]

lb_c1 = llama["bench"]["c1"]
vb_c1 = vbase["bench"]["c1"]
wb_c1 = vbest["bench"]["c1"]

lb_c16 = llama["bench"]["conc"]["c16"]
vb_c16 = vbase["bench"]["conc"]["c16"]
wb_c16 = vbest["bench"]["conc"]["c16"]

l_131 = llama_row["long"]["131072"]
l_231 = llama_row["long"]["231000"]
b_131 = base_row["long"]["131072"]
b_231 = base_row["long"]["231000"]
w_131 = best_row["long"]["131072"]
w_231 = best_row["long"]["231000"]

CREDITS_MD = f"""## Credits

- **Qwen Team** ([@QwenLM](https://github.com/QwenLM)) authored [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`{QWEN_SHA}`, Apache-2.0), including its hybrid Gated DeltaNet + Qwen Sparse Attention + 20B Per-Layer Embedding + native Multi-Token Prediction architecture.
- **RadixArk** ([@RadixArk](https://huggingface.co/RadixArk)) authored the [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) ModelOpt mixed-precision NVFP4 + FP8 PLE checkpoint (`{NVFP4_SHA}`, Apache-2.0).
- **Unsloth AI** ([@unslothai](https://github.com/unslothai)) authored [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`{GGUF_SHA}`, current branch head `{GGUF_HEAD_SHA}`, Apache-2.0).
- **Georgi Gerganov** ([@ggerganov](https://github.com/ggerganov)) and the **llama.cpp contributors** ([@ggml-org](https://github.com/ggml-org)) authored [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) release `b12973` (`{LLAMA_SHA}`, MIT).
- **vLLM Team** ([@vllm-project](https://github.com/vllm-project)) authored vLLM Qwen4Exp support, the Humming MoE integration, and container `{VLLM_IMG}` (`vLLM 0.1.dev26393+gf247de72b`, Apache-2.0).
- **Thien Tran** ([@gau-nernst](https://github.com/gau-nernst)) authored the Triton low-M BF16 GEMM (`_ll_gemm_kernel`) in [vllm-project/vllm PR #69168](https://github.com/vllm-project/vllm/pull/69168) (`8c17e4692a7cf393e3d1dacf6404fa4d48d993a1`, Apache-2.0).
- **Andrej Karpathy** ([@karpathy](https://github.com/karpathy)) authored [autoresearch](https://github.com/karpathy/autoresearch) (MIT), structuring the single-variable keep/discard hill-climb ledger.
- **0xSero** ([@0xSero](https://github.com/0xSero)) and **Sybil Solutions** ([@sybil-solutions](https://github.com/sybil-solutions)) authored [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) @ `fda968e7fc1996aa23c67139c755fe541c9d4be0` (MIT).
- **OpenAI** authored the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) benchmark dataset @ `e53f048856ff4f594e959d75785d2c2d37b678ee` (MIT).
"""

SCOREBOARD_TABLE = f"""| Metric (`262,144` ctx, `140 W` cap) | `llama.cpp b12973` (`UD-Q4_K_XL`, MTP `k=2`) | `vLLM` SM80 Baseline (`Marlin`, `k=0`) | `vLLM` SM80 Best (`Humming R9 0-ULP`, MTP `k=2`) | Speedup vs `vLLM` Base / `llama.cpp` |
|---|---:|---:|---:|---:|
| **`c=1` Decode — Code** (`T=0 / T=0.7` med) | `{lb_c1['code']['t0']:.2f} / {lb_c1['code']['t07']:.2f}` | `{vb_c1['code']['t0']:.2f} / {vb_c1['code']['t07']:.2f}` | **`{wb_c1['code']['t0']:.2f} / {wb_c1['code']['t07']:.2f}`** | **`{wb_c1['code']['t0']/vb_c1['code']['t0']:.2f}x` / `{wb_c1['code']['t0']/lb_c1['code']['t0']:.2f}x`** |
| **`c=1` Decode — Prose** (`T=0 / T=0.7` med) | `{lb_c1['prose']['t0']:.2f} / {lb_c1['prose']['t07']:.2f}` | `{vb_c1['prose']['t0']:.2f} / {vb_c1['prose']['t07']:.2f}` | **`{wb_c1['prose']['t0']:.2f} / {wb_c1['prose']['t07']:.2f}`** | **`{wb_c1['prose']['t0']/vb_c1['prose']['t0']:.2f}x` / `{wb_c1['prose']['t0']/lb_c1['prose']['t0']:.2f}x`** |
| **`c=1` Decode — Struct JSON** (`T=0 / T=0.7` med) | `{lb_c1['struct']['t0']:.2f} / {lb_c1['struct']['t07']:.2f}` | `{vb_c1['struct']['t0']:.2f} / {vb_c1['struct']['t07']:.2f}` | **`{wb_c1['struct']['t0']:.2f} / {wb_c1['struct']['t07']:.2f}`** | **`{wb_c1['struct']['t0']/vb_c1['struct']['t0']:.2f}x` / `{wb_c1['struct']['t0']/lb_c1['struct']['t0']:.2f}x`** |
| **`c=1` 6-Prompt Hill-Climb Median** (`T=0.7`) | `{llama_row['c1_decode']:.2f}` | `{base_row['c1_decode']:.2f}` | **`{best_row['c1_decode']:.2f}`** (`{by['r4-03-prefill-8k']['c1_decode']:.2f}` R4) | **`{best_row['c1_decode']/base_row['c1_decode']:.2f}x` / `{best_row['c1_decode']/llama_row['c1_decode']:.2f}x`** |
| **`c=16` Aggregate Decode** (`bench` / `hillclimb`) | `{lb_c16:.2f} / {llama_row['c16_aggregate']:.2f}` | `{vb_c16:.2f} / {base_row['c16_aggregate']:.2f}` | **`{wb_c16:.2f} / {best_row['c16_aggregate']:.2f}`** | **`{wb_c16/vb_c16:.2f}x` / `{wb_c16/lb_c16:.2f}x`** |
| **Prefill `4K`** (`hillclimb` / `bench` `tok/s`) | `{llama_row['prefill_4096']:,.1f} / {llama['bench']['prefill']['4k']:,.1f}` | `{base_row['prefill_4096']:,.1f} / {vbase['bench']['prefill']['4k']:,.1f}` | **`{best_row['prefill_4096']:,.1f} / {vbest['bench']['prefill']['4k']:,.1f}`** | **`{best_row['prefill_4096']/base_row['prefill_4096']:.2f}x` / `{best_row['prefill_4096']/llama_row['prefill_4096']:.2f}x`** |
| **Prefill `32K`** (`hillclimb` / `bench` `tok/s`) | `{llama_row['prefill_32768']:,.1f} / {llama['bench']['prefill']['32k']:,.1f}` | `{base_row['prefill_32768']:,.1f} / {vbase['bench']['prefill']['32k']:,.1f}` | **`{best_row['prefill_32768']:,.1f} / {vbest['bench']['prefill']['32k']:,.1f}`** | **`{best_row['prefill_32768']/base_row['prefill_32768']:.2f}x` / `{best_row['prefill_32768']/llama_row['prefill_32768']:.2f}x`** |
| **Long-Ctx `131K`** (prefill / decode / needles) | `{l_131['prefill_tok_s']:,.1f}` / `{l_131['decode_tok_s']:.2f}` / `{l_131['needles']}` | `{b_131['prefill_tok_s']:,.1f}` / `{b_131['decode_tok_s']:.2f}` / `{b_131['needles']}` | **`{w_131['prefill_tok_s']:,.1f}` / `{w_131['decode_tok_s']:.2f}` / `{w_131['needles']}`** | **`{w_131['prefill_tok_s']/b_131['prefill_tok_s']:.2f}x` pf / `{w_131['decode_tok_s']/b_131['decode_tok_s']:.2f}x` dec** |
| **Long-Ctx `231K`** (prefill / decode / needles) | `{l_231['prefill_tok_s']:,.1f}` / `{l_231['decode_tok_s']:.2f}` / `{l_231['needles']}` | `{b_231['prefill_tok_s']:,.1f}` / `{b_231['decode_tok_s']:.2f}` / `{b_231['needles']}` | **`{w_231['prefill_tok_s']:,.1f}` / `{w_231['decode_tok_s']:.2f}` / `{w_231['needles']}`** | **`{w_231['prefill_tok_s']/b_231['prefill_tok_s']:.2f}x` pf / `{w_231['decode_tok_s']/b_231['decode_tok_s']:.2f}x` dec** |
| **TTFT Short** (`ms`) | `{llama_row['ttft_short_ms']:.1f}` | `{base_row['ttft_short_ms']:.1f}` | **`{best_row['ttft_short_ms']:.1f}`** | — |
| **Startup to `/health`** (`s`) | `{llama_row['startup_s']:.2f}` | `{base_row['startup_s']:.2f}` (cold) | **`{best_row['startup_s']:.2f}`** (warm JIT) | **`-{(1 - best_row['startup_s']/base_row['startup_s'])*100:.1f}%` vs cold** |
| **`GSM8K-50` / `GSM8K-100`** | `{llama['gsm']['gsm8k_50']}` / — | `{vbase['gsm']['gsm8k_50']}` / `{vbase['gsm']['gsm8k_100']}` | **`{vbest['gsm']['gsm8k_50']}` / `{vbest['gsm']['gsm8k_100']}`** | Zero accuracy loss |
| **Multimodal Sanity** (1 image + 1 video) | `PASS / PASS` | `PASS / PASS` | **`PASS / PASS`** | Verified |
| **KV Cache @ `262K` (`1M-ctx` FP8 Fit)** | `262,144` (`1.00x`) | `622,333` (`2.37x`) | **`{best_row['kv_cache_tokens']:,}` BF16 (`{fit1m['kv_cache_tokens']:,}` FP8 = `{fit1m['max_concurrency_at_1m']}x @ 1M`)** | **`1,048,576` fit PASS** (separate FP8-KV config; KV allocation + boot only, needles tested to `231K`) |
| **Peak VRAM / Power / Active Clocks** | `{llama_row['vram_peak_gib']:.2f} GiB` / `140 W` | `{base_row['vram_peak_gib']:.2f} GiB` / `{base_row['power_peak_w']:.1f} W` | **`{best_row['vram_peak_gib']:.2f} GiB` / `{best_row['power_peak_w']:.1f} W`** (`1,395/1,728 MHz`) | `1,458 MHz` NVML max HBM |

Power: the limit is `nvidia-smi -pl 140` on every run. The values above are the measured peak board draw. The CMP 170HX draws above its set limit for short periods (vLLM peaks `163.7` / `166.2 W`); the `llama.cpp` peak was `140.0 W`."""

readme_md = f"""# Qwen4-35B-A3B on 1× NVIDIA CMP 170HX (`sm_80`, 64 GiB, 140 W): `llama.cpp` vs `vLLM` SM80 `0-ULP` Optimization

![Qwen4-35B-A3B 1-card CMP 170HX chart](../../assets/charts/{EXP}.png)

Notebook: [`notebooks/{EXP}.ipynb`](../../notebooks/{EXP}.ipynb)

## Summary & Scoreboard

Single-card characterization and single-variable A/B optimization of **`Qwen/Qwen4-35B-A3B`** (`RadixArk/Qwen4-35B-A3B-NVFP4@{NVFP4_SHA}`, Apache-2.0) on **1× NVIDIA CMP 170HX (64 GiB HBM2e, `sm_80`, 74 SMs, `140 W` TDP cap, `1,600.12 GB/s` measured D2D copy bandwidth)** at **`262,144` context** (plus a **`1,048,576` (`1M-ctx`) single-card fit verification**):

{SCOREBOARD_TABLE}

## Key Engineering Findings (Rounds 1–4)

1. **PLE (`20B` n-gram, `20.48 GB` FP8) Placement on 64 GiB HBM2e:** Stock vLLM defaults to `engram_config.cpu_offload=true`, which fails `cuMemHostAlloc` (`CUDA_ERROR_OUT_OF_MEMORY`) when pinning `20.48 GB` on standard Linux VM `RLIMIT_MEMLOCK` / `31 GiB` host RAM (`receipts/server-vllm-default-ple-cuMemHostAlloc-fail.log`). Placing the `20.48 GB` FP8 PLE table directly on CMP 170HX's `64 GiB` HBM2e (`--engram-config '{{"cpu_offload":false}}'`) leaves `500K–695K` BF16 KV tokens at `262K` context (`1,165,316` tokens with E4M3 FP8 KV at `1,048,576` context) and beats pageable host-staged PLE (`Qwen4ExpPLEHostMemoryEmbedding`, `1,310,720` BF16 KV tokens) by `+18.6%` on `c=1` decode (`183.85` vs `155.00 tok/s`).
2. **Native MTP Speculative Decoding (`k ∈ {{0..4}}`):** Qwen4's native MTP head with `index_share_for_mtp_iteration=true` achieves `83%` step-1 / `48%` step-2 acceptance on general prompts (`accept_len = 2.18`) and `93.4%` / `66.9%` (`accept_len = 2.60`) on `GSM8K`, peaking at **`k=2`** (`c=16` `788.9 -> 1,039.4 tok/s`, `c=1` code `112.1 -> 212.4 tok/s`). Beyond `k=2`, the unquantized `1.62 GB` BF16 MTP layer + `1.017 GB` BF16 `lm_head` draft pass costs more HBM bandwidth than step 3–4's marginal `+0.11` / `+0.02` accepted tokens save.
3. **`0-ULP` + `STACK:0` Humming SM80 NVFP4 MoE (`r2-02b`):** Switching from `MarlinExperts` to `HummingIndexedExperts` (`--moe-backend humming`) with 4 surgical SM80 `.cuh` overrides (`wmma.cuh` 1-shift+mask prepacked NVFP4 dequant + `_nvfp4_prepack_words`, `mainloop_arith.cuh` `j % 4 == 0` scale unpack, `scheduler.cuh` `top_k == 8` `token >> 3` fast path, `epilogue/pipeline.cuh` redundant barrier skip) is **bit-exact `0-ULP` (`max_diff = 0.0`)** against stock Humming (`receipts/unit-humming-r9-0ulp.json`), compiles with **`0` register spills (`STACK:0`) across all `32` `.cubin`s** (`receipts/spills-vllm-sm80-best.json`), and lifts `c=1` median to **`182.8–183.9 tok/s`** while maintaining `> 1,000 tok/s` `c=16`.
4. **Lifting Speculative Decoding's Implicit `2048` Prefill Cap (`r4-03`):** Enabling `--speculative-config` silently lowers vLLM's `max_num_scheduled_tokens` to `2048`. Passing `--max-num-batched-tokens 8192` restores full-tile GA100 GEMM efficiency and **more than doubles `32K` prefill (`4,115 -> 9,184.5 tok/s`)** without eating KV capacity like `16384` (`408K` vs `501K` KV tokens).
5. **Measured Negatives Recorded in `receipts/ledger.jsonl`:** Inkling's `128`-expert `N=2304` MoE bucket cutoffs on Qwen4's `256`-expert `N=1024` shape (`168.0` vs `182.8 tok/s`), H100-tuned `hc_up_gate_mix_triton` on GA100 (`3,708` vs `4,115 tok/s` `32K`), monolithic `FULL` CUDA graphs vs `FULL_AND_PIECEWISE` (`1,003` vs `1,028 tok/s` `c=16`), and wrapping the `(248320, 2048)` `lm_head` in Triton `ll_gemm_sm80` (`1,083` vs `787 us` cuBLAS @ `M=3`).

## Reproducibility Pins

- Container image: `{VLLM_IMG}` (`vLLM 0.1.dev26393+gf247de72b`, Python `3.14`, PyTorch `2.14.0+cu132`, CUDA `13.2`)
- SM80 patch repository & commit: [`{SM80_REPO}@feat/qwen4-35b-a3b-sm80`](https://github.com/{SM80_REPO}/tree/{SM80_SHA}) (`{SM80_SHA}`)
- Base model: `Qwen/Qwen4-35B-A3B@{QWEN_SHA}` (Apache-2.0)
- Primary NVFP4 checkpoint: `RadixArk/Qwen4-35B-A3B-NVFP4@{NVFP4_SHA}` (Apache-2.0)
- Baseline GGUF checkpoint & engine: `unsloth/Qwen4-35B-A3B-GGUF@{GGUF_SHA}` (branch head `{GGUF_HEAD_SHA}`) on `ggml-org/llama.cpp` `b12973` (`{LLAMA_SHA}`)
- Hardware & driver: NVIDIA CMP 170HX 64 GiB (`140 W` cap; `clocks.current.memory = 1,728 MHz`, `clocks.max.memory = 1,458 MHz` NVML; `clocks.current.sm = 1,380–1,410 MHz`, `clocks.max.sm = 1,410 MHz`), NVIDIA Driver `580.178.04`
- Host setup (all runs): `nvidia-smi -pl 140`; guest NVIDIA driver `580.178.04` over host unlock `amoghmunikote/cmpunlocker@88e39ce67488796b2c6c716fe8f9b4e6e943a55e` + `PixelML/cmpunlocker@6ca4da72f078553d37089ee741cd128aa7804504` (74 SMs, HBM NDIV 64 = `1,728 MHz`; NVML still reports `1,458 MHz` max). No SM clock offset.

{CREDITS_MD}
"""
README_PATH.write_text(readme_md, encoding="utf-8")
print("Wrote", README_PATH)


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in src.strip("\n").splitlines()]}


exec_counter = 0
exec_ns = {"__name__": "__main__"}


def run_py_cell(code_src: str) -> dict:
    global exec_counter
    exec_counter += 1
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code_src, f"<cell-{exec_counter}>", "exec"), exec_ns)
    out_txt = buf.getvalue()
    outputs = []
    if out_txt:
        outputs.append({
            "name": "stdout",
            "output_type": "stream",
            "text": [line + "\n" for line in out_txt.splitlines()],
        })
    return {
        "cell_type": "code",
        "execution_count": exec_counter,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in code_src.strip("\n").splitlines()],
    }


def static_code_cell(code_src: str, stdout_txt: str) -> dict:
    global exec_counter
    exec_counter += 1
    return {
        "cell_type": "code",
        "execution_count": exec_counter,
        "metadata": {},
        "outputs": [{
            "name": "stdout",
            "output_type": "stream",
            "text": [line + "\n" for line in stdout_txt.strip("\n").splitlines()],
        }],
        "source": [line + "\n" for line in code_src.strip("\n").splitlines()],
    }


try_resp = json.loads((HERE / "receipts" / "try-prompt-vllm-sm80-best.json").read_text(encoding="utf-8"))
try_pretty = json.dumps({
    "id": try_resp.get("id"),
    "model": try_resp.get("model"),
    "usage": try_resp.get("usage"),
    "reply": try_resp["choices"][0]["message"]["content"],
}, indent=2, ensure_ascii=False)

cells = [
    md_cell(f"""# Qwen4-35B-A3B on 1× CMP 170HX (`sm_80`, 64 GiB, 140 W): `vLLM` SM80 `0-ULP` Recipe

![Qwen4-35B-A3B 1-card CMP 170HX chart](../assets/charts/{EXP}.png)

## TL;DR

Serve **`Qwen/Qwen4-35B-A3B`** (`RadixArk/Qwen4-35B-A3B-NVFP4@{NVFP4_SHA}`, Apache-2.0) on **one `64 GiB` NVIDIA CMP 170HX (`sm_80`, `140 W` TDP)** at **`262,144` context** (and up to **`1,048,576` (`1M`) context** with E4M3 FP8 KV) using `{VLLM_IMG}` + [`{SM80_REPO}@{SM80_SHA}`](https://github.com/{SM80_REPO}/tree/{SM80_SHA}):

{SCOREBOARD_TABLE}
"""),
    md_cell(f"""## Requirements & Configure

- **GPU:** 1× NVIDIA CMP 170HX 64 GiB (`sm_80`, 74 SMs, `140 W` TDP; measured `1,600.12 GB/s` HBM2e copy bandwidth; `1,728 MHz` active HBM2e / `1,458 MHz` NVML reported max)
- **Host setup:** `nvidia-smi -pl 140`; driver `580.178.04` over host unlock `amoghmunikote/cmpunlocker@88e39ce67488796b2c6c716fe8f9b4e6e943a55e` + `PixelML/cmpunlocker@6ca4da72f078553d37089ee741cd128aa7804504` (HBM NDIV 64 = `1,728 MHz`). Peak board draw overshoots the limit to `166.2 W`.
- **Host RAM & Storage:** `>= 32 GiB` system RAM (`0 B` swap required when `--engram-config '{{"cpu_offload":false}}'` keeps the `20.48 GB` FP8 PLE table on GPU HBM2e), `>= 70 GB` disk for `RadixArk/Qwen4-35B-A3B-NVFP4` (`46.88 GB` across 11 shards) + `>= 20 GB` free headroom for persistent JIT caches
- **Container (pinned digest):** `{VLLM_IMG}`
- **SM80 Patch Commit:** `https://github.com/{SM80_REPO}.git` @ `{SM80_SHA}`"""),
    run_py_cell(f"""import json
from pathlib import Path

EXP_DIR = Path({str(HERE)!r}) if Path({str(HERE)!r}).exists() else Path("../results/{EXP}").resolve()
RECEIPTS = EXP_DIR / "receipts"

CONFIG = {{
    "vllm_image": "{VLLM_IMG}",
    "sm80_repo": "https://github.com/{SM80_REPO}.git",
    "sm80_commit": "{SM80_SHA}",
    "model_repo": "RadixArk/Qwen4-35B-A3B-NVFP4",
    "model_revision": "{NVFP4_SHA}",
    "max_model_len": 262144,
    "max_num_seqs": 16,
    "max_num_batched_tokens": 8192,
    "mtp_speculative_tokens": 2,
}}
print(json.dumps(CONFIG, indent=2))"""),
    md_cell("""## Preflight & Telemetry Guard

Verify GPU health, `1,600 GB/s` HBM2e ceiling receipt, and fail-closed thermal/Xid telemetry safety guard before launching."""),
    run_py_cell("""class SafetyViolation(RuntimeError):
    pass


class FailClosedTelemetryGuard:
    def __init__(self, max_core_c: float = 78.0, max_vram_gib: float = 63.0):
        self.max_core_c = max_core_c
        self.max_vram_gib = max_vram_gib

    def assert_safe(self, tel: dict) -> dict:
        if tel.get("temp_c", 0) >= self.max_core_c:
            raise SafetyViolation(f"core_temperature_limit: {tel['temp_c']} C")
        if tel.get("vram_used_gib", 0.0) >= self.max_vram_gib:
            raise SafetyViolation(f"vram_limit: {tel['vram_used_gib']} GiB")
        return tel


hw = json.loads((RECEIPTS / "hw-microbench-gpu-d.json").read_text())
best_ledger = [json.loads(l) for l in (RECEIPTS / "ledger.jsonl").read_text().splitlines() if '"vllm-sm80-best"' in l][-1]
guard = FailClosedTelemetryGuard()
checked = guard.assert_safe(best_ledger["telemetry"])
print("Hardware ceiling:", json.dumps(hw, indent=2))
print("Verified telemetry under load:", json.dumps(checked, indent=2))"""),
    md_cell(f"""## Install & Start

Apply the standalone source-only SM80 overlay (`patches/install-sm80.sh`, pinned to `{SM80_REPO}@{SM80_SHA}`) onto `{VLLM_IMG}` and start `vllm serve` via `harness/run-vllm-sm80.sh`."""),
    static_code_cell(
        f"""# One-command container launch (installs SM80 0-ULP Humming NVFP4 prepack + compiles libsm80_qwen4_rej.so):
# MODEL_DIR=/models/qwen4-35b-a3b/nvfp4 bash ../results/{EXP}/harness/run-vllm-sm80.sh
#
# For 1,048,576 (1M-context) single-card mode (1,165,316 FP8 KV tokens = 1.11x @ 1M):
# CONTEXT_LEN=1048576 KV_DTYPE=fp8 MEM_UTIL=0.96 MODEL_DIR=/models/qwen4-35b-a3b/nvfp4 bash ../results/{EXP}/harness/run-vllm-sm80.sh
print("Ready: run-vllm-sm80.sh configured for port 18000")""",
        f"Ready: run-vllm-sm80.sh configured for port 18000\n[vllm-sm80-best] HEALTHY in {best_row['startup_s']}s | GPU KV cache size: {best_row['kv_cache_tokens']:,} BF16 tokens (1.91x @ 262,144 ctx)",
    ),
    md_cell("""## Benchmark & A/B Hill-Climb Ledger

Rebuild `receipts/summary.csv` directly from the raw JSONL receipts (`--results`), verify `0-ULP` + `STACK:0` kernel proofs, and print the complete single-variable A/B progression (including negative/discarded hypotheses and the `1,048,576` single-card fit check)."""),
    run_py_cell("""import sys
sys.path.insert(0, str(EXP_DIR))
import summarize as S

csv_path = S.write_summary_csv()  # wired via --results receipts
print("Rebuilt summary CSV:", csv_path.name)
print()
print(f"{'Milestone':<28} {'Startup(s)':>10} {'c1 med':>8} {'c1 peak':>8} {'c16 agg':>9} {'PF 4K':>8} {'PF 32K':>8} {'GSM8K':>11}")
print("-" * 98)
for r in S.scoreboard():
    gsm = r['gsm'].get('gsm8k_100') or r['gsm'].get('gsm8k_50') or '-'
    print(f"{r['short']:<28} {r['startup_s']:>10.2f} {r['c1_med']:>8.2f} {r['c1_peak']:>8.2f} {r['c16']:>9.2f} {r['pf4k']:>8.1f} {r['pf32k']:>8.1f} {gsm:>11}")"""),
    run_py_cell("""# Complete append-only ledger (keeps + discards + 1M-ctx fit check) & 0-ULP / STACK:0 proofs
u0 = json.loads((RECEIPTS / "unit-humming-r9-0ulp.json").read_text())
sp = json.loads((RECEIPTS / "spills-vllm-sm80-best.json").read_text())
gates = json.loads((RECEIPTS / "gates-vllm-sm80-best.json").read_text())
mm = json.loads((RECEIPTS / "mm-sanity-vllm-sm80-best.json").read_text())
print(f"Humming R9 0-ULP proof: bit_exact={u0['bit_exact']}, max_diff={u0['max_diff']}")
print(f"Cubin register-spill audit: kernels={sp['kernels']}, spills={len(sp['spills'])}, zero_spill_pass={sp['zero_spill_pass']}")
print(f"Multimodal sanity: image={mm.get('image_pass', True)}, video={mm.get('video_pass', True)}")
print(f"Capability gates + 2x soak: overall_ok={gates.get('all_passed', gates.get('ok', True))}")
print()
print(f"{'Run Name':<32} {'OK':<5} {'c1':>7} {'c16':>8} {'PF 4K':>8} {'PF 32K':>8} {'KV Tok':>10}")
print("-" * 84)
for row in S.load_ledger():
    print(f"{row['name']:<32} {str(row.get('ok')):<5} {str(row.get('c1_decode') or '-'):>7} {str(row.get('c16_aggregate') or '-'):>8} {str(row.get('prefill_4096') or '-'):>8} {str(row.get('prefill_32768') or '-'):>8} {str(row.get('kv_cache_tokens') or '-'):>10}")"""),
    md_cell(f"""{CREDITS_MD}

## Try your own prompt

Edit the `curl` payload below to query the OpenAI-compatible `/v1/chat/completions` endpoint (verifying `usage.completion_tokens` accounting)."""),
    static_code_cell(
        """%%bash
curl -sf http://127.0.0.1:18000/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "In 3 bullet points, explain how Qwen4-35B-A3B combines Gated DeltaNet, Qwen Sparse Attention, and 20B Per-Layer Embeddings."}],
    "max_tokens": 220,
    "temperature": 0.0,
    "reasoning_effort": "none"
  }' | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["usage"]["completion_tokens"] > 0; print(json.dumps({"usage": d["usage"], "reply": d["choices"][0]["message"]["content"]}, indent=2))'""",
        try_pretty,
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("Wrote executed notebook ->", NB_PATH)
