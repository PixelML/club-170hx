# Qwen4-35B-A3B-NVFP4 on 1× VFI-Unlocked 80 GiB CMP 170HX (`sm_80`, 126 SMs, 180 W): `vLLM` SM80 `0-ULP` Recipe

![Qwen4-35B-A3B-NVFP4 1-card 80 GiB CMP 170HX chart](../../assets/charts/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm.png)

Notebook: [`notebooks/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm.ipynb`](../../notebooks/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm.ipynb) · Prior 64 GiB baseline: [`notebooks/2026-12-04-qwen4-35b-a3b-1card-sm80-opt-vllm.ipynb`](../../notebooks/2026-12-04-qwen4-35b-a3b-1card-sm80-opt-vllm.ipynb)

## Summary & Scoreboard

Re-benchmark of the exact pinned **`RadixArk/Qwen4-35B-A3B-NVFP4`** + [`PixelML/sm80vllm`](https://github.com/PixelML/sm80vllm/tree/c2bd4bf33c599624346165b319f126727018536b) (`Humming R9 0-ULP` + native `MTP k=2` + GPU-resident `20.48 GB` FP8 PLE) stack on **1× VFI-unlocked NVIDIA CMP 170HX (`81,920 MiB` HBM2e, `126` SMs, `1,728 MHz` HBM2e / `NDIV=64`, `PCIe Gen3 ×16`, `180 W` cap)** versus our 2026-12-04 `64 GiB / 74 SM / 140 W` recipe and our 2026-12-31 `80 GiB` `llama.cpp b13876` GGUF run:

| Metric (`262,144` ctx BF16 KV unless noted) | `80 GiB` `llama.cpp b13876` (`UD-Q4_K_XL`, MTP `k=2`) | `64 GiB / 74 SM / 140 W` `vLLM` SM80 Best (2026-12-04) | **`80 GiB / 126 SM / 180 W` `vLLM` SM80 Best (Measured 2027-01-01)** | Gain vs `64 GiB` `vLLM` |
|---|---:|---:|---:|---:|
| **`c=1` Decode — Structured JSON** (`T=0`) | `176.2` | `212.32` | **`247.89`** | **`+16.8%`** |
| **`c=1` Decode — Coding** (`T=0`) | `76.3` | `212.43` | **`236.94`** | **`+11.5%`** |
| **`c=1` Decode — Prose** (`T=0`) | `72.3` | `150.17` | **`189.16`** | **`+26.0%`** |
| **`c=4` Aggregate** (Struct / Code / Prose) | `194.9 / 162.2 / 129.2` | — | **`460.3 / 438.7 / 474.3`** (`615.2 / 550.4` steady rep 1) | — |
| **`c=16` Aggregate — Coding** | — | `1,050.74` (bench) | **`1619.18`** (`120.8`/stream) | **`+54.1%`** |
| **`c=16` Aggregate — Structured / Prose** | — | `1,050.74` (bench) | **`1397.49`** (`1742.3` steady rep 1) / **`1380.16`** | **`+33.0%` / `+31.4%`** |
| **Short Prefill** (`4K` vs `7,644` tok) | `1,780` (`3.8K`) | `9,231.2` (`4K`) | **`12,818.5`** (TTFT `0.60 s`) | **`+38.9%`** |
| **Long Prefill** (`32K` vs `31,344` tok) | `4,017` (`15.2K`) | `9,061.2` (`32K`) | **`11,608.1`** (rep 1 `11,901.6`, TTFT `2.63 s`) | **`+28.1%`** |
| **KV Cache @ `262K` (BF16 KV)** | `131,072` (`1.00×`) | `500,274` (`1.91×`) | **`1,088,597`** (`26.66 GiB`, **`4.15× @ 262K`**) | **`2.18×`** |
| **KV Cache @ `1,048,576` (`1M-ctx`, E4M3 FP8 KV)** | — | `1,165,316` (`1.11×`) | **`2,480,726`** (`30.04 GiB`, **`2.37× @ 1M`**) | **`2.13×`** |
| **Correctness & Multimodal** | `5/5`, Vision `PASS` | `99/100` GSM8K, Image+Video `PASS` | **`5/5` greedy, Vision `PASS`** (`"Red and blue"`) | Identical `0-ULP` weights/kernels |
| **Peak VRAM / Thermals / Power / Xids** | `70.64 GiB` / `80 °C` / `79.9 W` avg / `0` | `59.16 GiB` / `64 °C` / `166.2 W` peak / `0` | **`75.80 GiB` / `76 °C` med (`81 °C` max) / `108.0 W` avg (`201.2 W` peak) / `0` Xids** | — |

## Key Engineering Notes & Limitations

1. **Why `80 GiB` + `126` SMs + `180 W` unlocks both throughput and `1M`-context headroom:** With the `20.48 GB` FP8 PLE table and model weights pinned 100% in HBM2e (`~49 GiB`), adding `16 GiB` of HBM2e more than **doubles** the remaining KV cache pool (`26.66 GiB` BF16 = `1,088,597` tokens, fitting a full `1M`-token sequence even in BF16; `30.04 GiB` FP8 = `2,480,726` tokens = **`2.37×` concurrency at `1,048,576` context** on a single card). Meanwhile, unlocking `74 → 126` SMs (`+70.3%`) and `140 → 180 W` lifts `c=16` compute-bound batch decode by **`+54.1%`** (`1,050.7 → 1,619.2 tok/s`) and uncached prefill by **`+28–39%`** (`9.1–9.2K → 11.6–12.8K tok/s`).
2. **Cold-shape warmup in `c=4` and `c=16` rep 0 (preserved in medians):** First-time batch shapes (`structured-c4`, `coding-c4`, `structured-c16`) triggered one-time graph/kernel warmup on rep 0 (`TTFT 1.58–1.99 s`), pulling the 2-rep medians down (`460.3 / 438.7` at `c=4`; `1,397.5` at `structured-c16`). Rep 1 reached steady-state **`615.2` (`structured-c4`)**, **`550.4` (`coding-c4`)**, and **`1,742.3 tok/s` (`structured-c16`)**, while `coding-c16` (`1,621.4 / 1,617.0`) and `prose-c16` (`1,384.7 / 1,375.6`) were steady across both reps.
3. **Thermal & power disclosure:** The GPU ran under `nvidia-smi -pl 180` inside a passive-heatsink server chassis with a quiet front-fan policy. Core temperature held a **`76 °C` median** across `55` telemetry samples and touched **`81 °C` transiently** during the peak `c=16` burst (`201.2 W` short overshoot above the `180 W` cap, `108.0 W` mean) before dropping back to `73 °C` with **`0` NVIDIA Xids**. Because our club continuous guideline is `<= 80 °C`, operators running sustained `c=16` bursts on passive CMP 170HX cards should verify forced chassis airflow or drop the cap to `160 W`.
4. **Scope not re-measured in this run:** `GSM8K-100` (`99/100`), `0-ULP` unit proofs (`max_diff=0.0`), and `32/32` zero-spill `.cubin` checks were proven on the identical container digest, `sm80vllm` commit, and model revision in our 2026-12-04 notebook and were not repeated here; this pass verified `5/5` greedy correctness and single-image vision `PASS`. The `1,048,576` (`1M-ctx`) FP8 KV run verified cold boot (`282 s`), KV cache allocation (`30.04 GiB`, `2,480,726` tokens), and `/health` readiness (not `1M`-token needle recall).

## Reproducibility Pins

- **Container image:** `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (`torch 2.14.0+cu132`, `CUDA 13.2`, `vLLM 0.1.dev26393+gf247de72b`, Apache-2.0)
- **SM80 patch source:** [`PixelML/sm80vllm`](https://github.com/PixelML/sm80vllm/tree/c2bd4bf33c599624346165b319f126727018536b) @ `c2bd4bf33c599624346165b319f126727018536b` (applied via `results/2026-12-04-qwen4-35b-a3b-1card-sm80-opt-vllm/patches/install-sm80.sh`)
- **Model checkpoint:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) @ `7d83fac3c8f038eebf69d6373e332853fb5001a7` (Apache-2.0)
- **Hardware & driver:** 1× VFI-unlocked NVIDIA CMP 170HX (`81,920 MiB` HBM2e, `sm_80`, `126` SMs, `1,728 MHz` active HBM2e / `NDIV=64`, `1,410 MHz` max SM, `PCIe Gen3 ×16`, `180 W` cap), NVIDIA Driver `615.71.09`, Linux kernel `7.0.2-6-pve`
- **Host setup commands:**
  - `nvidia-smi -pm 1 && nvidia-smi -pl 180`
  - VFI `80 GiB` + SM/PCIe unlock per `darkmaniac7/cmp170hx-8gb-vfi-tools` + HBM `NDIV=64` (`1,728 MHz`) via `cachenetics/170tune@5eb4775063b6cc055607ee5affecd210b13f0156`. Driver base: `PixelML/cmpunlocker@6ca4da72f078553d37089ee741cd128aa7804504`. The host also ran local driver patches that this pin does not contain (PCIe Gen3, post-GSP memory clock, 80 GB geometry), and the `cmp170hx-8gb-vfi-tools` commit was not recorded, so the driver build is not yet reproducible from these pins alone
- **Launch & benchmark scripts:** [`harness/run-qwen4-nvfp4-80gb.sh`](harness/run-qwen4-nvfp4-80gb.sh) and [`harness/bench_1card.py`](harness/bench_1card.py)

## Credits

- **Qwen Team** ([@QwenLM](https://github.com/QwenLM)) authored [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0).
- **RadixArk** ([@RadixArk](https://huggingface.co/RadixArk)) authored [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (`7d83fac3c8f038eebf69d6373e332853fb5001a7`, Apache-2.0).
- **vLLM Team** ([@vllm-project](https://github.com/vllm-project)) authored vLLM Qwen4Exp, Humming MoE, and container `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (Apache-2.0).
- **Thien Tran** ([@gau-nernst](https://github.com/gau-nernst)) authored the Triton low-M BF16 GEMM (`vllm-project/vllm#69168`).
- **Amogh Munikote** ([@amoghmunikote](https://github.com/amoghmunikote)) authored [cmpunlocker](https://github.com/amoghmunikote/cmpunlocker) (`88e39ce67488796b2c6c716fe8f9b4e6e943a55e`); **Cachenetics** ([@cachenetics](https://github.com/cachenetics)) authored `170tune`; **darkmaniac7** ([@darkmaniac7](https://github.com/darkmaniac7)) authored [cmp170hx-8gb-vfi-tools](https://github.com/darkmaniac7/cmp170hx-8gb-vfi-tools).
