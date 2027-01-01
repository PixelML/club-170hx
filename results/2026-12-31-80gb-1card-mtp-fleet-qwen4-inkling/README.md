# 4-Card Parallel Single-GPU MTP Fleet on VFI-Unlocked 80 GiB CMP 170HX (`Qwen4-35B-A3B` 100% HBM2e & `Inkling-2-Mini` `DSpark k=7`)

![4-card parallel single-GPU MTP fleet chart](../../assets/charts/2026-12-31-80gb-1card-mtp-fleet-qwen4-inkling.png)

Notebook: [`notebooks/2026-12-31-80gb-1card-mtp-fleet-qwen4-inkling.ipynb`](../../notebooks/2026-12-31-80gb-1card-mtp-fleet-qwen4-inkling.ipynb)

## Summary & Scoreboard

Simultaneous 4-card single-GPU benchmark on **4× VFI-unlocked 80 GiB NVIDIA CMP 170HX (`1,728 MHz` HBM2e, `180 W` cap)** comparing all four Phase 3 models side-by-side and focusing on the **64 GiB → 80 GiB VFI-unlock uplift** for **`Qwen4-35B-A3B`** (`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` + `mmproj` + MTP `k=2`, now **100% GPU HBM2e with zero CPU PLE offload**) and **`Inkling-2-Mini`** (`thinkingmachines/Inkling-2-Mini` on `vLLM SM80` + `DSpark k=7` at `180 W`).

| Model (1× `80 GiB` CMP 170HX, `180 W`) | Spec Method | `c=1` OFF → ON Struct (`tok/s`) | `c=1` OFF → ON Code (`tok/s`) | `c=1` OFF → ON Prose (`tok/s`) | `c=4` agg Struct / Code / Prose (`tok/s`) | Steady Long Prefill (`tok/s`) | Peak VRAM / Temp | Smoke / Vision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **NemoChonk-Nano-95B-A7B** (`llama.cpp b13876`) | `MTP k=3` (`Q8_0`) | `97.9 → 144.3` (`1.47×`) | `97.9 → 101.7` | `97.9 → 110.4` | `147.9 / 193.1 / 190.9` | `2,415` (`10.9K`) | `58.8 GiB` / `78 °C` | `4/5` (`T=0`) · **PASS** |
| **Muse-Glimmer-1.5-30B** (`llama.cpp b13876`) | `DFlash-2 k=15` | `46.2 →` **`386.9`** (`8.37×`) | `45.3 →` **`217.9`** (`4.81×`) | `43.4 → 93.9` (`2.16×`) | **`378.6 / 289.8`** / `137.9` | `1,674` (`10.9K`) | `21.3 GiB` / `79 °C` | **`5/5`** · **PASS** |
| **Qwen4-35B-A3B** (`llama.cpp b13876`, **100% HBM2e**) | `MTP k=2` | `114.0 → 176.2` (`1.55×`, `+49%` vs 64G CPU-PLE) | `77.1 → 76.3` | `73.9 → 72.3` | `194.9 / 162.2 / 129.2` | `4,017` (`15.2K`, `+50%` vs 64G) | `70.6 GiB` / `80 °C` | **`5/5`** · **PASS** |
| **Inkling-2-Mini** (`vLLM SM80` + `sm80-patch`) | `DSpark k=7` | `81.7 →` **`323.1`** (`3.95×`, `+71%` vs 64G) | `81.6 → 142.0` (`1.74×`) | `81.7 →` **`145.9`** (`+55%` vs 64G) | `368.0 / 232.6 /` **`337.2`** | **`7,563`** (`11.4K`) | `28.6 GiB` / `72 °C` | **`5/5`** · text-only |

## Reproducibility Pins

- **`Qwen4-35B-A3B` GGUF:** `unsloth/Qwen4-35B-A3B-GGUF` @ `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` (`UD-Q4_K_XL` + `mmproj-BF16.gguf`) on `llama.cpp b13876` inside `nvidia/cuda@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66`
- **`Inkling-2-Mini`:** `thinkingmachines/Inkling-2-Mini` @ `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` on `vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e` + `results/2026-11-21-inkling-2-mini-1card-vllm-sm80-dspark-vs-llamacpp/patches/`
- **Hardware & driver:** 4× VFI-unlocked NVIDIA CMP 170HX (`81,920 MiB` × 4, `1,728 MHz` HBM2e, `180 W` cap), NVIDIA Driver `615.71.09`

## Credits

- **Qwen Team** ([@QwenLM](https://github.com/QwenLM)) authored `Qwen4-35B-A3B`; **Unsloth AI** ([@unslothai](https://github.com/unslothai)) authored `unsloth/Qwen4-35B-A3B-GGUF`.
- **Thinking Machines Lab** ([@thinking-machines-lab](https://github.com/thinking-machines-lab)) authored `Inkling-2-Mini` and its DSpark drafter; **vLLM Team** authored `vllm/vllm-openai:inkling-2-mini`.
- **Mistral AI & NVIDIA** authored `NemoChonk-Nano-95B-A7B-Preview`; **Meta (`meta-models`)** authored `Muse-Glimmer-1.5-30B-GGUF`; **Inco AI** authored DFlash-2; **ggml-org** authored `llama.cpp b13876`.
