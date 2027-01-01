# Muse Glimmer 1.5 30B (`QAD INT4` + `DFlash-2 k=15` + Vision/Video) on 1× 80 GiB CMP 170HX

![Muse Glimmer 1.5 30B 1-card CMP 170HX chart](../../assets/charts/2026-12-31-muse-glimmer-1.5-30b-1card-80gb-dflash2-llamacpp.png)

Notebook: [`notebooks/2026-12-31-muse-glimmer-1.5-30b-1card-80gb-dflash2-llamacpp.ipynb`](../../notebooks/2026-12-31-muse-glimmer-1.5-30b-1card-80gb-dflash2-llamacpp.ipynb)

## Summary & Scoreboard

Single-card evaluation of **`meta-models/Muse-Glimmer-1.5-30B-GGUF`** (`QAD INT4-Q4_K` `15 GB` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` `1.8 GB` + `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` `1.6 GB`, rev `916bf4e6737f6e99751310a7d4c569f21da516aa`) on **1× VFI-unlocked 80 GiB CMP 170HX (`sm_80`, `1,728 MHz` HBM2e, `180 W` cap)** using `llama.cpp b13876`.

| Metric (`65,536` ctx, `-np 4`, `180 W` cap) | DFlash-2 OFF (`--spec-type none`) | DFlash-2 ON (`--spec-type draft-dflash -n 15`) | Speedup |
|---|---:|---:|---:|
| **`c=1` Structured (`tok/s`)** | `46.2` | **`386.9`** | **`8.37×`** (`69.3%` accept) |
| **`c=1` Coding (`tok/s`)** | `45.3` | **`217.9`** | **`4.81×`** (`37.3%` accept) |
| **`c=1` Prose (`tok/s`)** | `43.4` | **`93.9`** | **`2.16×`** (`12.4%` accept) |
| **`c=4` Aggregate (Struct / Code / Prose `tok/s`)** | — | **`378.6 / 289.8 / 137.9`** | — |
| **Prefill (`2,845` / `10,879` novel tokens)** | — | **`1,578 / 1,674 tok/s`** | TTFT `1.80 s` / `6.50 s` |
| **Correctness (`5/5`) & Vision Sanity** | — | **`5/5`** · **Vision `PASS`** | `"Left: red, Right: blue"` |
| **Peak VRAM / Core Temp / Mean Power** | `17.8 GiB` | **`21.3 GiB`** / `79 °C` / `88.2 W` | `58.7 GiB` KV headroom; `0` Xids |

## Reproducibility Pins

- **GGUF checkpoint + DFlash-2 + mmproj:** `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa`
- **Runtime & container:** `ggml-org/llama.cpp` `b13876` (`CUDA 12.8`) inside `nvidia/cuda@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66`
- **Hardware & driver:** 1× VFI-unlocked CMP 170HX (`81,920 MiB`, `1,728 MHz` HBM2e, `180 W` cap), NVIDIA Driver `615.71.09`

## Credits

- **Meta (`meta-models`)** authored [Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (`916bf4e6737f6e99751310a7d4c569f21da516aa`), its QAD INT4 weights, and image/video perception encoder.
- **Inco AI** authored the [DFlash-2](https://inco.ai/blog/dflash2/) block-diffusion speculative decoding method.
- **Georgi Gerganov** ([@ggerganov](https://github.com/ggerganov)) and **ggml-org** ([@ggml-org](https://github.com/ggml-org)) authored [llama.cpp](https://github.com/ggml-org/llama.cpp) `b13876` (MIT).
