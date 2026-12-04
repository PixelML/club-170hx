# Qwen4-35B-A3B on 1× NVIDIA CMP 170HX (`sm_80`, 64 GiB, 140 W): `llama.cpp` vs `vLLM` SM80 `0-ULP` Optimization

![Qwen4-35B-A3B 1-card CMP 170HX chart](../../assets/charts/2026-12-04-qwen4-35b-a3b-1card-sm80-opt-vllm.png)

Notebook: [`notebooks/2026-12-04-qwen4-35b-a3b-1card-sm80-opt-vllm.ipynb`](../../notebooks/2026-12-04-qwen4-35b-a3b-1card-sm80-opt-vllm.ipynb)

## Summary & Scoreboard

Single-card characterization and single-variable A/B optimization of **`Qwen/Qwen4-35B-A3B`** (`RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3c8f038eebf69d6373e332853fb5001a7`, Apache-2.0) on **1× NVIDIA CMP 170HX (64 GiB HBM2e, `sm_80`, 74 SMs, `140 W` TDP cap, `1,600.12 GB/s` measured D2D copy bandwidth)** at **`262,144` context** (plus a **`1,048,576` (`1M-ctx`) single-card fit verification**):

| Metric (`262,144` ctx, `140 W` cap) | `llama.cpp b12973` (`UD-Q4_K_XL`, MTP `k=2`) | `vLLM` SM80 Baseline (`Marlin`, `k=0`) | `vLLM` SM80 Best (`Humming R9 0-ULP`, MTP `k=2`) | Speedup vs `vLLM` Base / `llama.cpp` |
|---|---:|---:|---:|---:|
| **`c=1` Decode — Code** (`T=0 / T=0.7` med) | `124.63 / 122.26` | `112.07 / 108.49` | **`212.43 / 212.75`** | **`1.90x` / `1.70x`** |
| **`c=1` Decode — Prose** (`T=0 / T=0.7` med) | `86.79 / 87.97` | `111.02 / 107.70` | **`150.17 / 146.41`** | **`1.35x` / `1.73x`** |
| **`c=1` Decode — Struct JSON** (`T=0 / T=0.7` med) | `118.37 / 118.26` | `109.90 / 107.25` | **`212.32 / 195.72`** | **`1.93x` / `1.79x`** |
| **`c=1` 6-Prompt Hill-Climb Median** (`T=0.7`) | `98.70` | `107.36` | **`182.70`** (`183.85` R4) | **`1.70x` / `1.85x`** |
| **`c=16` Aggregate Decode** (`bench` / `hillclimb`) | `239.54 / 158.39` | `827.04 / 788.86` | **`1050.74 / 993.34`** | **`1.27x` / `4.39x`** |
| **Prefill `4K`** (`hillclimb` / `bench` `tok/s`) | `2,372.5 / 1,662.8` | `5,621.6 / 5,546.7` | **`9,231.2 / 8,954.8`** | **`1.64x` / `3.89x`** |
| **Prefill `32K`** (`hillclimb` / `bench` `tok/s`) | `2,855.0 / 2,686.3` | `4,563.3 / 5,048.1` | **`8,932.9 / 9,061.2`** | **`1.96x` / `3.13x`** |
| **Long-Ctx `131K`** (prefill / decode / needles) | `2,809.1` / `79.04` / `3/3` | `4,685.8` / `104.09` / `3/3` | **`8,355.5` / `213.56` / `3/3`** | **`1.78x` pf / `2.05x` dec** |
| **Long-Ctx `231K`** (prefill / decode / needles) | `2,335.2` / `84.90` / `3/3` | `5,087.3` / `105.53` / `3/3` | **`7,917.9` / `197.45` / `3/3`** | **`1.56x` pf / `1.87x` dec** |
| **TTFT Short** (`ms`) | `435.0` | `81.5` | **`93.9`** | — |
| **Startup to `/health`** (`s`) | `73.12` | `440.27` (cold) | **`249.80`** (warm JIT) | **`-43.3%` vs cold** |
| **`GSM8K-50` / `GSM8K-100`** | `50/50` / — | `50/50` / `98/100` | **`49/50` / `99/100`** | Zero accuracy loss |
| **Multimodal Sanity** (1 image + 1 video) | `PASS / PASS` | `PASS / PASS` | **`PASS / PASS`** | Verified |
| **KV Cache @ `262K` (`1M-ctx` FP8 Fit)** | `262,144` (`1.00x`) | `622,333` (`2.37x`) | **`500,274` BF16 (`1,165,316` FP8 = `1.11x @ 1M`)** | **`1,048,576` fit PASS** (separate FP8-KV config; KV allocation + boot only, needles tested to `231K`) |
| **Peak VRAM / Power / Active Clocks** | `58.78 GiB` / `140 W` | `58.56 GiB` / `163.7 W` | **`59.16 GiB` / `166.2 W`** (`1,395/1,728 MHz`) | `1,458 MHz` NVML max HBM |

Power: the limit is `nvidia-smi -pl 140` on every run. The values above are the measured peak board draw. The CMP 170HX draws above its set limit for short periods (vLLM peaks `163.7` / `166.2 W`); the `llama.cpp` peak was `140.0 W`.

## Key Engineering Findings (Rounds 1–4)

1. **PLE (`20B` n-gram, `20.48 GB` FP8) Placement on 64 GiB HBM2e:** Stock vLLM defaults to `engram_config.cpu_offload=true`, which fails `cuMemHostAlloc` (`CUDA_ERROR_OUT_OF_MEMORY`) when pinning `20.48 GB` on standard Linux VM `RLIMIT_MEMLOCK` / `31 GiB` host RAM (`receipts/server-vllm-default-ple-cuMemHostAlloc-fail.log`). Placing the `20.48 GB` FP8 PLE table directly on CMP 170HX's `64 GiB` HBM2e (`--engram-config '{"cpu_offload":false}'`) leaves `500K–695K` BF16 KV tokens at `262K` context (`1,165,316` tokens with E4M3 FP8 KV at `1,048,576` context) and beats pageable host-staged PLE (`Qwen4ExpPLEHostMemoryEmbedding`, `1,310,720` BF16 KV tokens) by `+18.6%` on `c=1` decode (`183.85` vs `155.00 tok/s`).
2. **Native MTP Speculative Decoding (`k ∈ {0..4}`):** Qwen4's native MTP head with `index_share_for_mtp_iteration=true` achieves `83%` step-1 / `48%` step-2 acceptance on general prompts (`accept_len = 2.18`) and `93.4%` / `66.9%` (`accept_len = 2.60`) on `GSM8K`, peaking at **`k=2`** (`c=16` `788.9 -> 1,039.4 tok/s`, `c=1` code `112.1 -> 212.4 tok/s`). Beyond `k=2`, the unquantized `1.62 GB` BF16 MTP layer + `1.017 GB` BF16 `lm_head` draft pass costs more HBM bandwidth than step 3–4's marginal `+0.11` / `+0.02` accepted tokens save.
3. **`0-ULP` + `STACK:0` Humming SM80 NVFP4 MoE (`r2-02b`):** Switching from `MarlinExperts` to `HummingIndexedExperts` (`--moe-backend humming`) with 4 surgical SM80 `.cuh` overrides (`wmma.cuh` 1-shift+mask prepacked NVFP4 dequant + `_nvfp4_prepack_words`, `mainloop_arith.cuh` `j % 4 == 0` scale unpack, `scheduler.cuh` `top_k == 8` `token >> 3` fast path, `epilogue/pipeline.cuh` redundant barrier skip) is **bit-exact `0-ULP` (`max_diff = 0.0`)** against stock Humming (`receipts/unit-humming-r9-0ulp.json`), compiles with **`0` register spills (`STACK:0`) across all `32` `.cubin`s** (`receipts/spills-vllm-sm80-best.json`), and lifts `c=1` median to **`182.8–183.9 tok/s`** while maintaining `> 1,000 tok/s` `c=16`.
4. **Lifting Speculative Decoding's Implicit `2048` Prefill Cap (`r4-03`):** Enabling `--speculative-config` silently lowers vLLM's `max_num_scheduled_tokens` to `2048`. Passing `--max-num-batched-tokens 8192` restores full-tile GA100 GEMM efficiency and **more than doubles `32K` prefill (`4,115 -> 9,184.5 tok/s`)** without eating KV capacity like `16384` (`408K` vs `501K` KV tokens).
5. **Measured Negatives Recorded in `receipts/ledger.jsonl`:** Inkling's `128`-expert `N=2304` MoE bucket cutoffs on Qwen4's `256`-expert `N=1024` shape (`168.0` vs `182.8 tok/s`), H100-tuned `hc_up_gate_mix_triton` on GA100 (`3,708` vs `4,115 tok/s` `32K`), monolithic `FULL` CUDA graphs vs `FULL_AND_PIECEWISE` (`1,003` vs `1,028 tok/s` `c=16`), and wrapping the `(248320, 2048)` `lm_head` in Triton `ll_gemm_sm80` (`1,083` vs `787 us` cuBLAS @ `M=3`).

## Reproducibility Pins

- Container image: `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (`vLLM 0.1.dev26393+gf247de72b`, Python `3.14`, PyTorch `2.14.0+cu132`, CUDA `13.2`)
- SM80 patch repository & commit: [`PixelML/sm80vllm@feat/qwen4-35b-a3b-sm80`](https://github.com/PixelML/sm80vllm/tree/c2bd4bf33c599624346165b319f126727018536b) (`c2bd4bf33c599624346165b319f126727018536b`)
- Base model: `Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb` (Apache-2.0)
- Primary NVFP4 checkpoint: `RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3c8f038eebf69d6373e332853fb5001a7` (Apache-2.0)
- Baseline GGUF checkpoint & engine: `unsloth/Qwen4-35B-A3B-GGUF@742bc191ff171a5678cc369d5d82436612426e23` (branch head `85a51187d937d87d799be9a10fa30732ee31432c`) on `ggml-org/llama.cpp` `b12973` (`59b716523f1ba73be12a9f0f51eb4c072b7fa523`)
- Hardware & driver: NVIDIA CMP 170HX 64 GiB (`140 W` cap; `clocks.current.memory = 1,728 MHz`, `clocks.max.memory = 1,458 MHz` NVML; `clocks.current.sm = 1,380–1,410 MHz`, `clocks.max.sm = 1,410 MHz`), NVIDIA Driver `580.178.04`
- Host setup (all runs): `nvidia-smi -pl 140`; guest NVIDIA driver `580.178.04` over host unlock `amoghmunikote/cmpunlocker@88e39ce67488796b2c6c716fe8f9b4e6e943a55e` + `PixelML/cmpunlocker@6ca4da72f078553d37089ee741cd128aa7804504` (74 SMs, HBM NDIV 64 = `1,728 MHz`; NVML still reports `1,458 MHz` max). No SM clock offset.

## Credits

- **Qwen Team** ([@QwenLM](https://github.com/QwenLM)) authored [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`, Apache-2.0), including its hybrid Gated DeltaNet + Qwen Sparse Attention + 20B Per-Layer Embedding + native Multi-Token Prediction architecture.
- **RadixArk** ([@RadixArk](https://huggingface.co/RadixArk)) authored the [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) ModelOpt mixed-precision NVFP4 + FP8 PLE checkpoint (`7d83fac3c8f038eebf69d6373e332853fb5001a7`, Apache-2.0).
- **Unsloth AI** ([@unslothai](https://github.com/unslothai)) authored [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`742bc191ff171a5678cc369d5d82436612426e23`, current branch head `85a51187d937d87d799be9a10fa30732ee31432c`, Apache-2.0).
- **Georgi Gerganov** ([@ggerganov](https://github.com/ggerganov)) and the **llama.cpp contributors** ([@ggml-org](https://github.com/ggml-org)) authored [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) release `b12973` (`59b716523f1ba73be12a9f0f51eb4c072b7fa523`, MIT).
- **vLLM Team** ([@vllm-project](https://github.com/vllm-project)) authored vLLM Qwen4Exp support, the Humming MoE integration, and container `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (`vLLM 0.1.dev26393+gf247de72b`, Apache-2.0).
- **Thien Tran** ([@gau-nernst](https://github.com/gau-nernst)) authored the Triton low-M BF16 GEMM (`_ll_gemm_kernel`) in [vllm-project/vllm PR #69168](https://github.com/vllm-project/vllm/pull/69168) (`8c17e4692a7cf393e3d1dacf6404fa4d48d993a1`, Apache-2.0).
- **Andrej Karpathy** ([@karpathy](https://github.com/karpathy)) authored [autoresearch](https://github.com/karpathy/autoresearch) (MIT), structuring the single-variable keep/discard hill-climb ledger.
- **0xSero** ([@0xSero](https://github.com/0xSero)) and **Sybil Solutions** ([@sybil-solutions](https://github.com/sybil-solutions)) authored [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) @ `fda968e7fc1996aa23c67139c755fe541c9d4be0` (MIT).
- **OpenAI** authored the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) benchmark dataset @ `e53f048856ff4f594e959d75785d2c2d37b678ee` (MIT).

