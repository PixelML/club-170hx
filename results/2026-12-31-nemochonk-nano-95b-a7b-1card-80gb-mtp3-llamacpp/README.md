# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) on 1× 80 GiB CMP 170HX (`llama.cpp b13876` + 3-Token MTP + Vision)

![NemoChonk-Nano-95B 1-card 80 GiB CMP 170HX chart](../../assets/charts/2026-12-31-nemochonk-nano-95b-a7b-1card-80gb-mtp3-llamacpp.png)

Notebook: [`notebooks/2026-12-31-nemochonk-nano-95b-a7b-1card-80gb-mtp3-llamacpp.ipynb`](../../notebooks/2026-12-31-nemochonk-nano-95b-a7b-1card-80gb-mtp3-llamacpp.ipynb)

## Summary & Scoreboard

Single-card evaluation of **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`95.2B` total / `6.7B` active hybrid GDP + Sparse-MQA MoE, 1M context, native Pixtral vision, 3-token MTP) using **`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`** (`UD-Q4_K_XL` `53.4 GB` + `mtp-Q8_0` `3.5 GB` + `mmproj-BF16` `3.4 GB`, rev `230bd63684ec5070de38c6feecec8ce2767de429`) on **1× VFI-unlocked 80 GiB NVIDIA CMP 170HX (`sm_80`, `1,728 MHz` HBM2e, `180 W` cap)**. Total VRAM footprint (`58.8 GiB` with `131,072` context and `4` slots) cannot fit on a stock `64 GiB` card without CPU offload.

| Metric (`131,072` ctx, `-np 4`, `180 W` cap) | Speculation OFF (`--spec-type none`) | Native MTP `k=3` (`mtp-Q8_0.gguf`) | Speedup / Notes |
|---|---:|---:|---|
| **`c=1` Structured (`tok/s`)** | `97.9` | **`144.3`** | **`1.47×`** (`68.4%` accept) |
| **`c=1` Coding (`tok/s`)** | `97.9` | **`101.7`** | `1.04×` (`36.1%` accept) |
| **`c=1` Prose (`tok/s`)** | `97.9` | **`110.4`** | `1.13×` (`41.2%` accept) |
| **`c=4` Aggregate (Struct / Code / Prose `tok/s`)** | — | **`147.9 / 193.1 / 190.9`** | `193.1 tok/s` coding peak |
| **Prefill (`2,736` / `10,854` novel tokens)** | — | **`1,976 / 2,415 tok/s`** steady (`1,091 / 1,568` 2-rep med) | TTFT `1.38 s` / `4.50 s` steady |
| **Correctness (`T=0`) & Vision Sanity** | — | `4/5` (`T=0` greedy loop on case 5) · **Vision `PASS`** | `"Left half: red. Right half: blue."` |
| **Peak VRAM / Core Temp / Mean Power** | `55.9 GiB` | **`58.8 GiB`** / `78 °C` / `80.6 W` | `0` Xids; ran concurrently with 3 other cards |

## Reproducibility Pins

- **Base model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `001e8a39c5a0559a4da5683056bcc5547f0a2a18` (Mistral 5 Ecosystem Open-Weight License)
- **GGUF checkpoint:** `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` @ `230bd63684ec5070de38c6feecec8ce2767de429` (`UD-Q4_K_XL` + `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` + `mmproj-BF16.gguf`)
- **Runtime & container:** `ggml-org/llama.cpp` release `b13876` (`llama-b13876-bin-ubuntu-cuda-12.8-x64.tar.gz`) inside `nvidia/cuda@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66`
- **Hardware & driver:** 1× VFI-unlocked NVIDIA CMP 170HX (`81,920 MiB`, `1,728 MHz` HBM2e, `180 W` cap), NVIDIA Driver `615.71.09`

## Credits

- **Mistral AI** and **NVIDIA (Nemotron Coalition)** authored [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`001e8a39c5a0559a4da5683056bcc5547f0a2a18`).
- **Unsloth AI** ([@unslothai](https://github.com/unslothai)) authored [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`230bd63684ec5070de38c6feecec8ce2767de429`).
- **Georgi Gerganov** ([@ggerganov](https://github.com/ggerganov)) and **ggml-org** ([@ggml-org](https://github.com/ggml-org)) authored [llama.cpp](https://github.com/ggml-org/llama.cpp) `b13876` (MIT).
