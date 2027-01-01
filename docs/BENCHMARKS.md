# Benchmarks

Results here are application measurements on the tested CMP 170HX setup. They are not vendor specifications or theoretical estimates. This page is the normalized comparison index; raw manifests, commands, and receipts stay in the model repositories.

A benchmark is not complete when it has only prose and numbers. Every row here is backed by a runnable artifact: an executed notebook in [`notebooks/`](../notebooks/README.md) with dated receipts under [`results/`](../results/README.md), or a self-contained reproduction folder in [`recipes/`](../recipes/README.md). Both carry clean recorded outputs, structured source data, a generated chart, and a final editable API request.

## Evidence tiers

A row is **publication-safe** only when the full sanitized receipt chain (manifest, commands, redacted outputs, exact model/runtime pins) is merged in the owning model repository. Rows whose receipts are unmerged are **pending evidence repair**: their owning tickets repair the evidence chain, and the numbers are not decision-grade until then. The README scoreboard mirrors these statuses.

## Normalized matrix

`—` = not presented without sanitized stable evidence. Do not interpolate or compare unlike metrics.

| Workload | Quant / runtime | Cards | Context | Concurrency | Prefill | Decode | Aggregate | TTFT | ITL | Quality / success | Power / thermals | Energy | Status | Evidence |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| Qwen4-35B-A3B-NVFP4 (`80 GiB` VFI unlock) | ModelOpt NVFP4 + GPU-resident FP8 PLE (`7d83fac3c8f038eebf69d6373e332853fb5001a7`) · `vLLM` SM80 `Humming R9 0-ULP` + `MTP k=2` (`PixelML/sm80vllm@c2bd4bf33c599624346165b319f126727018536b`) | 1 (`80 GiB` VFI unlock, `126` SMs, `1,728 MHz` HBM) | 262,144 BF16 (`1,088,597` KV = `4.15×`); 1,048,576 FP8 fit (`2,480,726` KV = `2.37× @ 1M`) | c=1/4/16 | `12,819 tok/s` @ `7.6K` (`+38.9%`) / `11,608` @ `31.3K` (`+28.1%`) | `247.9` struct / `236.9` code / `189.2` prose (`T=0`) | `1,619.2` code (`+54.1%` vs 64G) / `1,397.5` struct (`1,742.3` steady) / `1,380.2` prose (`c=16`) | `90 ms` (`c=1`) / `0.59 s` (`7.6K`) / `2.63 s` (`31.3K` rep 1) | — | `5/5` greedy; Vision `PASS` (`Red and blue`); identical `0-ULP` stack to Dec 4 `99/100` GSM8K | `180 W` cap (`108.0 W` mean / `201.2 W` peak); `75.80 GiB` VRAM; `76 °C` med / `81 °C` transient peak, `0` Xid | — | Publication-safe (1M FP8 fit = boot + KV alloc) | [Result card](../results/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm/README.md) · [Notebook](../notebooks/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm.ipynb) |
| Qwen4-35B-A3B-NVFP4 in VMs (80 GB cards, passthrough) | Same image, engine patch, model and script as the row above · driver in the guest | 1, and 4 at once with one copy each (126/126/112/110 SMs, PCIe Gen1 x16) | 262,144 (1,130,621 KV tokens = 4.31x) | c=1/4/16 | 9,013 tok/s @ 7.6K / 8,174 @ 31.3K | 224 JSON / 209 code / 167 prose | 1,295 JSON / 1,199 code / 1,009 prose (`c=16`, 1 card); 3,516 for 4 cards at 16 users each, 175 s, whole-request timing | 0.85 s (7.6K) / 3.83 s (31.3K) | — | 5/5 and image pass on 3 cards; text, image and 37.6K-token checks pass on 4 | 140 W cap; 4 cards at once: 76 °C core / 84 °C memory peak, `0` Xid | — | Publication-safe (script not run on the 112 SM card) | [Result card](../results/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm/README.md#same-stack-in-vms-140-w-pcie-gen1-up-to-4-cards-measured-2027-01-02) · [Notebook](../notebooks/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm.ipynb) |
| DeepSeek-V4.1-Flash-1214 | Original MXFP4+MXFP8 weights · MoNaiZi 1.1.2, DSpark, P2P on | 4 · TP4 (80 GB unlock, Gen2 x16) | 131,072 | c=1/2/4/8/16/32 | 6,206 tok/s at 83K, 3,327-5,012 at 6.7K (1 run each, cold) | 400 count / 355 code / 188 explain / 179 JSON / 133 story (c=1) | 1,353-1,382 code, 645-717 mixed (c=32); 887-930 code (c=8) | 1.34-2.01 s at 6.7K, 13.43 s at 83K | — | 5/5 answers, 5/5 hidden-number lengths, 0 of 424 requests rejected | 140 W cap, 138 W mean while busy, 77 °C core, 83 °C memory, 0 Xid | — | Measured, one short session | [Result card](../results/2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p/README.md) · [Notebook](../notebooks/2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p.ipynb) |
| NemoChonk-Nano-95B-A7B-Preview | Unsloth `UD-Q4_K_XL` + `mtp-Q8_0` (`k=3`) + Pixtral `mmproj-BF16` · `llama.cpp b13876` | 1 (`80 GiB` VFI unlock) | 131,072 (`-np 4`) | c=1/4 | `2,415 tok/s` steady @ `10.9K` (`1,568` 2-rep med) | `144.3` struct (`1.47×`) / `101.7` code / `110.4` prose (`97.9` MTP off) | `193.1` code / `190.9` prose / `147.9` struct (`c=4`) | `4.50 s` @ `10.9K` (`1.38 s` @ `2.7K`) | — | `4/5` at `T=0` greedy (case 5 reasoning loop); Vision `PASS` | `180 W` cap; `58.8 GiB` VRAM, `78 °C` max, `80.6 W` mean, `0` Xid | — | Publication-safe (ran in 4-card parallel fleet) | [Result card](../results/2026-12-31-nemochonk-nano-95b-a7b-1card-80gb-mtp3-llamacpp/README.md) · [Notebook](../notebooks/2026-12-31-nemochonk-nano-95b-a7b-1card-80gb-mtp3-llamacpp.ipynb) |
| Muse-Glimmer-1.5-30B | QAD `INT4-Q4_K` + `DFlash-2 k=15` + image/video `mmproj` · `llama.cpp b13876` | 1 (`80 GiB` VFI unlock) | 65,536 (`-np 4`) | c=1/4 | `1,674 tok/s` @ `10.9K` (`1,578` @ `2.8K`) | `386.9` struct (`8.37×`) / `217.9` code (`4.81×`) / `93.9` prose (`2.16×`) | `378.6` struct / `289.8` code / `137.9` prose (`c=4`) | `6.50 s` @ `10.9K` (`1.80 s` @ `2.8K`) | — | `5/5` correctness; Vision `PASS` | `180 W` cap; `21.3 GiB` VRAM, `79 °C` max, `88.2 W` mean, `0` Xid | — | Publication-safe (ran in 4-card parallel fleet) | [Result card](../results/2026-12-31-muse-glimmer-1.5-30b-1card-80gb-dflash2-llamacpp/README.md) · [Notebook](../notebooks/2026-12-31-muse-glimmer-1.5-30b-1card-80gb-dflash2-llamacpp.ipynb) |
| Qwen4-35B-A3B (`80 GiB` All-GPU HBM2e) | Unsloth `UD-Q4_K_XL` + `mmproj` + native `MTP k=2` (zero CPU PLE offload) · `llama.cpp b13876` | 1 (`80 GiB` VFI unlock) | 131,072 (`-np 4`) | c=1/4 | `4,017 tok/s` @ `15.2K` (`+50%` vs 64G) | `176.2` struct (`1.55×`, `+49%` vs 64G) / `76.3` code / `72.3` prose | `194.9` struct / `162.2` code / `129.2` prose (`c=4`) | `3.80 s` @ `15.2K` (`1.78 s` @ `3.8K`) | — | `5/5` correctness; Vision `PASS` | `180 W` cap; `70.6 GiB` VRAM, `80 °C` max, `79.9 W` mean, `0` Xid | — | Publication-safe (ran in 4-card parallel fleet) | [Result card](../results/2026-12-31-80gb-1card-mtp-fleet-qwen4-inkling/README.md) · [Notebook](../notebooks/2026-12-31-80gb-1card-mtp-fleet-qwen4-inkling.ipynb) |
| Inkling-2-Mini (`80 GiB` VFI unlock) | NVFP4+MXFP8 · `vllm/vllm-openai` (`inkling-2-mini`) + SM80 patch + `DSpark k=7` | 1 (`80 GiB` VFI unlock) | 65,536 (`max_seqs=16`) | c=1/4 | `7,563 tok/s` steady @ `11.4K` (`4,879` 2-rep med) | `323.1` struct (`3.95×`, `+71%` vs 64G) / `142.0` code / `145.9` prose (`+55%` vs 64G) | `368.0` struct / `232.6` code / `337.2` prose (`c=4`) | `1.50 s` steady @ `11.4K` (`0.37 s` @ `2.9K`) | — | `5/5` correctness | `180 W` cap; `28.6 GiB` VRAM, `72 °C` max, `59.1 W` mean, `0` Xid | — | Publication-safe (ran in 4-card parallel fleet) | [Result card](../results/2026-12-31-80gb-1card-mtp-fleet-qwen4-inkling/README.md) · [Notebook](../notebooks/2026-12-31-80gb-1card-mtp-fleet-qwen4-inkling.ipynb) |
| DeepSeek-V4.1-Flash-1214 | Official OOTB MXFP4+MXFP8 (`1589ebaad349c28fa53ee02584ff0b48c1728522`) · `vllm/vllm-openai` (`inkling-2-mini`) + SM80 source overlay (`FULL` graphs, Host-SHM AR, Engram HotCache v2, `DSpark k=5`, P2P off) | 4 · TP4 (`80 GiB` VFI unlock, `474` SMs, `1,728 MHz` HBM, Gen3 ×16) | 65,536 configured (`159,829` FP8 KV tokens, `2.44×`) | c=1/4/8 | `2,431 tok/s` warm `8K` (`158` cold on ZFS `1M`) | `310.57` struct / `225.85` code / `40.23` prose (`c=1`, `20.6×` Arm 0) | `790.62` struct / `381.23` code / `149.61` prose (`c=8`) | `2.96 s` warm `8K` (`46.1 s` cold ZFS `1M`) | `19.1 / 20.5 / 68.1 ms` per 5-tok draft step | `5/5` correctness on all 6 passing arms; `12/12` bit-exact Arm 4 vs Arm 3 (`0.0010`); `6/12` Arm 5 vs Arm 0 (`0.0335`, med `64`) | `180 W` cap; Arm 5 mean `84.4 W/card`, max `81 °C` core, `0` Xid | — | Publication-safe (P2P-off OOTB recipe) | [Result card](../results/2026-12-31-deepseek-v4.1-flash-1214-ootb-4card-tp4-sm80-opt-vllm/README.md) · [Notebook](../notebooks/2026-12-31-deepseek-v4.1-flash-1214-ootb-4card-tp4-sm80-opt-vllm.ipynb) |
| GLM-5.3-Flash | AWQ W4A16 (compressed-tensors) · vLLM sm80, PP4 partition 14,12,12,7 + native MTP k=3 | 4 · PP4 | 393,216 configured; 131,042 prompt tokens measured | c=1/2/4/8/16 | 1,128 tok/s at 4k, 1,752 tok/s at 16k (degraded link) | 87.6 tok/s (c=1, temp 0, median of 3, clean) / 67.9 tok/s (c=1, temp 0.7 + `ignore_eos`, median of 5) | 78.4 tok/s (c=16, degraded link) | 3.67 s at 4k, 9.44 s at 16k (warm, streaming, degraded link) | 10.1-13.4 ms/token across 336-131,042 prompt tokens | GSM8K 49/50, HumanEval 19/20 pass@1, structured output 10/10 at the checkpoint's sampling defaults; functional gates PASS; no lossless verdict available (greedy is not reproducible with speculation on or off) | 48-53 C across 3 stability rounds; instantaneous samples 64.8-215.6 W against a 180.00 W enforced limit; integrated energy untested | — | Publication-safe; recipe of record | [Result card](../results/2026-09-05-glm-5.3-flash-4card-pp4-vllm/README.md) · [Notebook](../notebooks/2026-09-05-glm-5.3-flash-4card-pp4-vllm.ipynb) · [Guide](models/glm-5.3-flash.md) |
| GLM-5.3-Flash | EXL3 4.05bpw · exllamav3 1.4.6 + TabbyAPI | 4 · manual `gpu_split` | 32,768 (max_seq_len); ~2,048 effective per request under Q8 cache | c=1/2/4/8, 1 warmup + 3 reps | ~358.5 tok/s warm (2,954 in, 180 W) | 25.2 tok/s (c=1, 180 W) | 44.6 tok/s (c=8, 180 W) | 0.73–1.78 s (180 W) | — | 20/20 golden corpus (keyword-match) | **180 W cap (verified, canonical):** 221.6 W mean / 352.4 W peak (4-card total, coincident-peak artifact); peak 51 °C, no Xid/ECC. 250 W (2026-09-02, accidental default, retained for comparison): 26.9 tok/s (c=1) / 44.8 tok/s (c=8), 234.7 W mean / 302.3 W peak, peak 49 °C. | — | Publication-safe | [Result card](../results/2026-09-03-glm-5.3-flash-exl3-4gpu-tabbyapi/README.md) · [Guide](models/glm-5.3-flash.md) |
| GLM-5.3-Flash | UD-IQ4_XS · llama.cpp (0069971) | 4 · layer split | 16,384 | c=1; ladder 1/2/4; soak c=2 | — | 17.73 tok/s median (c=1) | ~17.5–17.7 tok/s (c=2/4) | — | — | 21/26 local tasks · 41/41 soak reps | Snapshot only: 40.10–44.49 W, core 41–43 °C, mem 45–55 °C, VRAM 32,656–42,312 / 65,536 MiB; limit not queried | Snapshot proxy only, not integrated | Publication-safe; superseded by the EXL3 row above | [Run manifest](https://github.com/PixelML/GLM-5.3-Flash-CMP-170HX/blob/7fc71e00925f7b7902764aab7d08b6d923aaaea4/results/phase63/run-manifest.json) · [Result card](results/2026-08-30-glm-5.3-flash-ud-iq4xs-llamacpp-cmp170hx.md) |
| GLM-5.3-Flash | NVFP4 | 3 | — | — | — | — | — | — | — | — | — | — | Not compatible (SM121 weights on SM80) | [Negative results](#negative-results-matter) |
| Qwen3.8-27B | W4A16 AutoRound + DFlash2 k=7 · vLLM | 1 (3 cards tested) | 64k | c=1 | 1,946 tok/s | 136.38 tok/s (256 tok) / 122.00 (900 tok) | — | 190.8 ms | — | 3 cards, 3 runs | 180 W cap; peak 51 °C core / 61 °C memory | — | Measured 2026-08-30 | [Repo](https://github.com/PixelML/Qwen3.8-27B-CMP-170HX) |
| Qwen3.8-27B | W4A16 GPTQ · vLLM sm80, **Jev classification reads** (`/v1/systemone`) | 1 · TP1, no spec decode | 8,192 | c=1 (reads); 2 concurrent determinism check; production: 16 clients, 5 permutation reads/annotation | — (no generation) | — (no generation) | 7.1 reads/s (p50 141.7 ms/read, warm prefix cache; 133.0 ms cache-busted); production 4,201 annotations/h avg (76.6/min steady), 1,952 tok/s prefill, answer 12.0 s mean per request under load | — | — | accuracy 0.571 (n=42 author-labelled, 95% CI 0.42-0.71); Brier 0.5494; ECE 0.274 at T=1; a fitted T (2.16) does not generalise (leave-one-out ECE 0.301); label distributions bit-identical on repeat and across 2 concurrent requests; option-order L1 shift up to 0.639 with argmax flip; production run 19,045 annotations, 0 failures, prefix-cache hit 0.0% | 180 W cap (178 W mean in production); no Xid/ECC | — | Publication-safe; classification path only, not a calibration claim | [results/2026-09-20-qwen3.8-27b-w4a16-jev-1card-vllm](results/2026-09-20-qwen3.8-27b-w4a16-jev-1card-vllm/README.md) · [notebook](notebooks/2026-09-20-qwen3.8-27b-w4a16-jev-1card-vllm.ipynb) |
| Qwen3.8-27B | Ninfer sm_80 fork, MTP spec-on vs. spec-off vs. vLLM+DFlash2 control | 1 | 64k | c=1 | — | 38.16 tok/s spec-on / 29.95 spec-off (control: 138.6 tok/s) | — | 2.1 ms (Ninfer, decode) | — | 3 samples/case | 180 W cap; peak 195.9–203.0 W, 67–69 °C (Ninfer, above cap reading) | — | Measured 2026-09-02, negative for Ninfer | [results/2026-09-02-qwen3.8-27b-ninfer-ab](../results/2026-09-02-qwen3.8-27b-ninfer-ab/README.md) |
| DeepSeek-V4-Flash-0731 | FP8 · SM80 vLLM fork · PP3 · DSpark k=5 | 3 | 16,384 | c=1, three prompt classes | 2,965 tok/s (5,399 in) | 83.3 tok/s aggregate (73.4 / 72.4 / 116.6) | — | — | — | 400 tok × 3 classes | 180 W cap | acceptance 5.07–5.32 | Measured 2026-08-30 | [Repo](https://github.com/PixelML/DeepSeek-V4-Flash-0731-CMP-170HX) |
| DeepSeek-V4-Flash-Vision-Exp | FP8 · SM80 vLLM fork | 4 · PP4 · DSpark k=6 | 16,384 | c=1; ladder 1/2/4/8/16 | 2,352 tok/s warm (362 tok/s first cold prefill) (2,941 input tokens) | 97.4 tok/s (median of 3; 57.6–123.5) (c=1) | 165.5 tok/s (median of 3; 140.3–203.2) @ c=4; failed (device-side assert, reproduced twice) @ c=16 | 0.394 s warm | — | Text passed; image not served on this path | — | — | Benchmark in progress; supersedes the earlier ladder | [Repo](https://github.com/PixelML/DeepSeek-V4-Flash-Vision-Exp-CMP-170HX) · [Section](#deepseek-v4-flash-vision-exp-four-cards) |
| DeepSeek-V4-Flash-Vision-Exp | FP8 → BF16 fallback · reference TP4 runtime + SM80 patches | 4 · TP4 | ≤ ~1,024 input tokens (OOM above) | batch 1 | 512 tokens in ~8.7–9.8 s | 0.88–0.93 tok/s (3 × 401 tokens) | — | ~2.05–2.08 s proxy | — | Real-image completion PASS; no-image and wrong-image controls PASS | — | — | Correctness evidence only, not a performance result | [Repo](https://github.com/PixelML/DeepSeek-V4-Flash-Vision-Exp-CMP-170HX) · [Milestone](#vision-correctness-milestone) |
| DeepSeek-V4-Flash-Vision-Exp | FP8 · SM80 vLLM fork | 4 · PP4 · DSpark k=6 | 262,144 (max-model-len; 65,000 verified) | c=1, prefill ladder only | 5,261 tok/s @ 65,000 in (2,397 @ 2,941 in) | not measured (crash before decode phase) | — | 12.36 s wall @ 65,000 in (proxy) | — | Needle/decode/vision untested — engine crash at 131,000-token fixture build | 250 W cap (post-reboot, before 180 W was re-applied); 180 W re-measure pending; peak 51 °C, no Xid/ECC | — | Partial; engine crash above 65k, not restarted | [Results](results/2026-09-02-deepseek-v4-flash-vision-exp-4card-longctx-262k/RESULTS.md) · [Section](models/deepseek-v4-flash-vision-exp.md#long-context-max-model-len-262144-measured-2026-09-02) |

## GLM-5.3-Flash AWQ W4A16, four cards, vLLM sm80 PP4 + MTP k=3 (publication-safe, recipe of record)

**Measured 2026-09-05.** 4 x 64 GiB CMP 170HX at the 180 W club cap, no NVLink.
Pipeline parallelism with `VLLM_PP_LAYER_PARTITION=14,12,12,7` (45 hidden
layers, sparse-MLA counts 3/3/3/2 per stage), native MTP at
`num_speculative_tokens=3`, `--max-model-len 393216`,
`--no-enable-prefix-caching`, `--gpu-memory-utilization 0.90`, `--max-num-seqs 8`,
`--max-num-batched-tokens 4096`, `VLLM_PP_MAX_DECODE_REQS_PER_BATCH=2`,
`VLLM_GLM5N_SIDECAR_BLOCK_SIZE=256`, `--limit-mm-per-prompt image:0,video:0`. Checkpoint
`wtdcode/GLM-5.3-Flash-AWQ-W4A16` @ `abd7b07719111f137e1de8a0c1b7e01c11b74d1a`.
Image `ghcr.io/pixelml/club-170hx:vllm-glm53-sm80-pp-20260905`
(`sha256:62f612b49614523e6a46e1493d35d3efd1f363917129d38cc923a31053693bfb`).

This supersedes the TP4 vLLM lane. TP is link-bound on this fabric: with no
NVLink, every all-reduce crosses PCIe and the topology runs at the width of its
worst rank. When one card's link retrained from x8 to x1, TP4 fell from 70.5 to
14.4 tok/s under an unchanged protocol while PP4 held 60.8 tok/s on the same
box — about 4.2x more link-tolerant.

**Link caveat.** Every aggregate, prefill and TTFT number in this section was
measured with one card at PCIe Gen1 x1 against a slot ceiling of x8 (the other
three at x8, x16, x16). They are lower bounds. c=1 decode is link-insensitive
under PP4 — one hidden-state hop of roughly 50 KB per decode step.

**Draft-depth sweep, c=1 decode, one boot per depth:**

| | k=2 | **k=3** | k=5 | k=7 |
|---|---:|---:|---:|---:|
| Best clean workload, temp 0, median of 3 (tok/s) | 81.89 counting | **87.55 math** | 82.10 json | 91.44 math |
| Median, temp 0.7 + `ignore_eos`, 5 reps (tok/s) | 56.54 | **67.91** | 51.26 | 38.13 |
| Draft acceptance rate | 74.0% | 65.4% | 46.6% | 37.3% |
| Mean accepted length | 2.48 | 2.96 | 3.33 | 3.61 |

Per-verified-token cost on this box is not flat, so depth does not pay for
itself: k=7 wins math alone and loses code, counting and prose. Acceptance, not
depth, is the lever.

**Measurement note (2026-09-06):** `bench_glm53.py`'s `median_tok_s_warm` field
used a sorted-index pick, not a true median, and was wrong for the 4-rep warm
set (e.g. k=3 read 80.66 tok/s there against a true warm median of 74.28). The
row above was already computed independently as the median of all 5 reps
(the declared P2 protocol) and is unaffected; the harness is fixed at the
source so future receipts don't reintroduce the bug.

**Decode vs context (c=1, 512 output tokens, 3 reps, medians):** 98.6 tok/s at
336 prompt tokens, then flat at 74.9-81.5 tok/s from 2,024 through 131,042
tokens. Prompt processing rises from 592 to 2,038 tok/s over the same range
(degraded link). Warm TTFT equals cold TTFT at every length because prefix
caching is off in this recipe. Chart:
[`assets/charts/2026-09-05-glm-5.3-flash-pp4-context-sweep.png`](../assets/charts/2026-09-05-glm-5.3-flash-pp4-context-sweep.png).

**Concurrency (4k prompt, 256 out, temp 0.7 + `ignore_eos`, degraded link):**
c=1 30.2, c=2 49.8, c=4 44.4, c=8 75.5, c=16 78.4 tok/s aggregate; success rate
1.0 at every level.

**Quality and stability.** At the checkpoint's own sampling defaults
(temperature 1.0, top_p 0.95): GSM8K 49/50, HumanEval 19/20 pass@1, structured
output 10/10, with both failures inspected. Sustained stability: 3/3 rounds of
c=8, 24/24 requests, zero Xid, 48-53 C, throughput rising across rounds.

**No lossless verdict is available, and that is a finding.** Greedy output on
this stack is not reproducible: speculation on disagrees with itself on 11 of 20
prompts (60.98% token match) and speculation **off** disagrees with itself on 14
of 20 (50.18%). Speculation is therefore not the cause. The on-versus-off row
(10% identical, 33.59% token match) sits below both noise floors and cannot be
read as a speculation effect. Do not build a regression check on bit-identical
output from this stack.

**What the drafter is worth:** the sweep now carries a measured k=0 row
(speculation off): P1 best clean workload 42.94 tok/s, P2 median 41.95 tok/s,
KV pool 1,331,200 tokens, boot 795 s. Speculation off is flat at 42-43 tok/s on
every workload, so the drafter is what creates the spread between workloads,
because acceptance is what varies. MTP k=3 is **1.62x** that on the P2 protocol
and up to 2.06x per P1 workload.

The uplift is quoted under the declared protocol — median of five repetitions,
cold rep included, applied identically to both arms. Warm-only and peak
aggregations give 1.77x and 2.20x from the same receipts and are not used,
because they would compare the two arms on different rules.

**NVFP4 is not viable on this pool** (measured, two attempts, same signature).
SM80 has no native FP4, so the checkpoint widens on load to about 60 GiB
resident per card against roughly 45 GiB of weight share on disk, and the
mixture-of-experts conversion runs out of memory during weight load, before a
KV budget exists. Neither utilisation (0.90, 0.85) nor context length (393,216,
131,072) moves it: a hardware-generation limit, not a tuning problem.

**Boots 8/8** for this recipe, 795-1,263 s.

**Negative result kept:** the public DFlash2 block drafter at k=7, a large win on
the upstream author's NVFP4 checkpoint, is a net loss on our AWQ W4A16 one —
draft acceptance 41.6% against MTP k=3's 65.4%, code and prose roughly halved,
degenerate text on the code workload, and a KV pool cut to 1.33x from 3.04x.
This, not the card count and not PP4, is why the upstream headline figure does
not reproduce here.

Full tables, receipts and the failure history:
[result card](../results/2026-09-05-glm-5.3-flash-4card-pp4-vllm/README.md),
[notebook](../notebooks/2026-09-05-glm-5.3-flash-4card-pp4-vllm.ipynb),
[guide page](models/glm-5.3-flash.md).

## GLM-5.3-Flash EXL3 4.05bpw, four cards, exllamav3 + TabbyAPI (publication-safe)

**Measured 2026-09-02, re-measured at the correct power cap 2026-09-03:** 4 × 64 GiB CMP 170HX, manual `gpu_split: [48, 48, 48, 48]` GB per card (not tensor-parallel — TP raises `NotImplementedError` for `Glm5NextForConditionalGeneration` in exllamav3 1.4.6), `max_seq_len: 32768`, `cache_size: 32768`, `cache_mode: Q8`, `reasoning: true`, drafting disabled. Model: `turboderp/GLM-5.3-Flash-exl3`, branch `4.05bpw`, revision `2a30229e67012798ba9f0cd832bb78abf4c363d5`. Runtime: exllamav3 1.4.6+cu128.torch2.10.0, served via TabbyAPI. This replaces the UD-IQ4_XS GGUF row below as the recommended recipe for this checkpoint family.

**Power cap correction (2026-09-03):** the 2026-09-02 ladder ran at the vBIOS default 250 W by accident — no per-card cap had been set that session. A re-measure at the verified 180 W club-standard cap found no consistent throughput difference outside run-to-run noise. **180 W is the canonical cap; the table below is the 180 W re-measure**, with the 250 W figures kept alongside for comparison.

**Context-length update (resolved 2026-09-03):** with `cache_mode: Q8`, any single request whose context exceeds about 2,048 tokens fails with a 503 — GLM-5.3-Flash's DeepSeek Sparse Attention path (`index_topk: 2048`) does not support a quantized MLA cache in this exllamav3 build. Switching to `cache_mode: FP16` lifts the cap: validated up to 262,144-token context (250,000 prompt tokens tested, no OOM/crash), now the recommended default for long context. The concurrency ladder below is at `cache_mode: Q8` / short context and was not re-run at 262k. Full detail: [docs/models/glm-5.3-flash.md](models/glm-5.3-flash.md#context-limit-q8-cache-and-dsa-resolved-2026-09-03).

**180 W (verified cap, canonical):**

| Concurrency | Aggregate tok/s (mean of 3 reps) | Mean per-request tok/s |
|---|---:|---:|
| C1 | 25.2 | 25.2 |
| C2 | 35.3 | 18.0 |
| C4 | 43.2 | 11.0 |
| C8 | 44.6 | 8.2 |

**250 W (accidental default, 2026-09-02, retained for comparison):**

| Concurrency | Aggregate tok/s (mean of 3 reps) | Mean per-request tok/s |
|---|---:|---:|
| C1 | 26.9 | 26.9 |
| C2 | 31.1 | 15.6 |
| C4 | 41.7 | 10.5 |
| C8 | 44.8 | 8.3 |

| Metric | Value (180 W, canonical) | Value (250 W, comparison) |
|---|---:|---:|
| Prefill, warm (2,954-token prompt post chat-template) | ~358.5 tok/s | ~354 tok/s |
| TTFT | 0.73–1.78 s (3 reps) | 5.57 s cold / 0.39 s warm |
| Golden corpus (20 prompts, keyword-match) | 20/20 | 20/20 |
| n-gram speculative decoding | -7.2% vs. no draft (shipped with drafting disabled) | — |
| Power (4-card total) | 221.6 W mean / 352.4 W peak (coincident-peak artifact) | 234.7 W mean / 302.3 W peak (C4 load run) |
| Peak core temperature | 51 °C, no Xid/ECC | 49 °C, no Xid/ECC through c=8 |
| Per-card VRAM | GPU0 48,468 / GPU1 47,982 / GPU2 47,982 / GPU3 12,084–12,116 MiB | (unchanged) |

Reasoning must be enabled (`reasoning: true`) or chain-of-thought leaks into `content`; `max_tokens >= 128` is needed for short factual answers even with reasoning parsed correctly (`max_tokens=32` reproducibly returns `content: null`). Full write-up, boot-topology notes, and the executed notebook: [docs/models/glm-5.3-flash.md](models/glm-5.3-flash.md), [notebooks/2026-09-03-glm-5.3-flash-exl3-4gpu-tabbyapi.ipynb](../notebooks/2026-09-03-glm-5.3-flash-exl3-4gpu-tabbyapi.ipynb), [results/2026-09-03-glm-5.3-flash-exl3-4gpu-tabbyapi/](../results/2026-09-03-glm-5.3-flash-exl3-4gpu-tabbyapi/README.md).

## GLM-5.3-Flash UD-IQ4_XS, four cards (publication-safe, superseded by the EXL3 recipe above)

**Measured:** 4 × 64 GiB CMP 170HX, layer split (`--tensor-split 1,1,1,1`), 16,384 context, unslothai/llama.cpp at commit 00699716c275498ff84d71e329178fe21cba56a6, driver 610.43.03, kernel 6.8, Ubuntu 22.04. Model: unsloth/GLM-5.3-Flash-GGUF at revision 2975ab414d30340466d8c51533c6e91f0cca64c1, 5-shard UD-IQ4_XS (~146 GiB).

| Metric | Value |
|---|---:|
| Decode, c=1 median (5 reps after 3 warmups) | 17.73 tok/s |
| End-to-end per task, c=1 | 14.44 s |
| Aggregate, c=2 and c=4 ladder (2 reps each) | ~17.5–17.7 tok/s (flat) |
| Soak, 20 min at c=2 | 41/41 reps ok, stable 17.5→17.7 tok/s |
| Quality, corrected 26-task pack | 21/26 (math 8/8, instruction 4/5, long-context 3/3, held-out math 4/4, held-out code 1/1, coding 1/3, held-out instruction 0/2) |
| Prefill / TTFT / ITL | — (not captured in sanitized receipts) |
| Power, end-of-run snapshot per card | 40.10 / 44.49 / 40.64 / 41.82 W (configured limit not queried) |
| Temperatures, end-of-run snapshot | core 41–43 °C, memory 45–55 °C (continuous/peak not recorded) |
| VRAM, end-of-run snapshot per card | 32,656–42,312 of 65,536 MiB |
| Energy | single-snapshot power proxy; not integrated energy and not a lower bound |
| Fault telemetry | continuous throttle/Xid/thermal telemetry not recorded this run; no fault-free-operation claim is made |

Aggregate curve flatness beyond c=4 and at longer contexts is untested. Result card: [results/2026-08-30-glm-5.3-flash-ud-iq4xs-llamacpp-cmp170hx.md](results/2026-08-30-glm-5.3-flash-ud-iq4xs-llamacpp-cmp170hx.md).

## Qwen3.8-27B NVFP4, one card — pending evidence repair

**Status:** the canonical sanitized receipts for the three-card runs are unmerged ([repo PR 1](https://github.com/PixelML/Qwen3.8-27B-CMP-170HX/pull/1)). The numbers below are platform context, not decision-grade, until that repair lands.

**Measured (context):** three separate CMP 170HX cards at a 180 W limit.

| Card | Decode, 256 output tokens | Decode, 900 output tokens | TTFT | Prefill |
|---|---:|---:|---:|---:|
| 0 | 135.31 tok/s | 121.28 tok/s | 201.2 ms | 1,957.3 tok/s |
| 1 | 140.27 tok/s | 124.78 tok/s | 189.7 ms | 1,954.7 tok/s |
| 2 | 133.57 tok/s | 119.94 tok/s | 181.4 ms | 1,926.0 tok/s |
| Mean | **136.38 tok/s** | **122.00 tok/s** | **190.8 ms** | **1,946.0 tok/s** |

Peak observed core temperature was 51 °C; peak observed memory temperature across the three runs was 61 °C. A single-card hosted reference reported 147.7 tok/s at 255 W; it is context, not a controlled apples-to-apples comparison.

Reproduction and raw outputs: [PixelML/Qwen3.8-27B-CMP-170HX](https://github.com/PixelML/Qwen3.8-27B-CMP-170HX).

## Qwen3.8-27B runtime A/B: vLLM vs. Ninfer sm_80 fork (measured 2026-09-02)

**Verdict: stay on vLLM + DFlash2.** The `Ithrial/ninfer-cmp170hx` sm_80 fork,
run with its own MTP speculative decoding, is 3.6x slower on decode256 than
the vLLM + DFlash2 control (38.16 vs. 138.6 tok/s) despite a higher measured
SM clock (1455 MHz vs. the control's 1170-1200 MHz sustained). With Ninfer's
speculation off, the gap widens to 4.6x (29.95 tok/s). The fork's peak power
draw (195.9-203.0 W) exceeded the 180 W cap reading configured on the card,
which is flagged as an open question about how the fork interacts with the
driver's power limit, not folded into the speed verdict.

| Metric | vLLM + DFlash2 (control) | Ninfer spec-on (MTP) | Ninfer spec-off |
|---|---:|---:|---:|
| decode256 | 138.6 tok/s | 38.16 tok/s | 29.95 tok/s |
| decode900 | 123.4 tok/s | 39.15 tok/s | 29.55 tok/s |
| Peak power | 190.5 W | 195.9 W | 203.0 W |
| Peak SM clock | 1170-1200 MHz sustained | 1455 MHz | 1455 MHz |

A prior attempt at this fork had crashed at warmup
(`gqa_attention_prefill.cu:64: CUDA_CHECK ... invalid argument`); that crash
did not recur on this run. Full protocol, per-sample data, and a
bandwidth-ceiling estimate:
[results/2026-09-02-qwen3.8-27b-ninfer-ab](../results/2026-09-02-qwen3.8-27b-ninfer-ab/README.md).

## DeepSeek-V4-Flash-0731, three cards — pending evidence repair

**Status:** canonical sanitized receipts are unmerged ([repo PR 1](https://github.com/PixelML/DeepSeek-V4-Flash-0731-CMP-170HX/pull/1)). Numbers below are platform context until the repair lands.

**Measured (context):** 3 × 64 GiB cards, pipeline parallel size 3, 180 W/card, FP8 KV cache, 16,384 maximum sequence length, and speculative decoding with `k=5`.

| Prompt class | Decode throughput |
|---|---:|
| Technical | 73.4 tok/s |
| Prose | 72.4 tok/s |
| Code | 116.6 tok/s |
| Aggregate | **83.3 tok/s** |

Measured prefill reached 2,965 tok/s at 5,399 input tokens. Draft-token acceptance ranged from 5.07 to 5.32 tokens, or roughly 81–86%. The 48-shard checkpoint was about 148 GB. Cold startup included approximately 22 minutes of weight loading from shared storage plus approximately seven minutes of CUDA graph capture.

The precompiled runtime image lacked `vllm._C` for this path; a source build was required. Full details: [PixelML/DeepSeek-V4-Flash-0731-CMP-170HX](https://github.com/PixelML/DeepSeek-V4-Flash-0731-CMP-170HX).

## DeepSeek-V4-Flash-Vision-Exp, four cards

**Checkpoint:** `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`, FP8 e4m3 weights,
48 shards, revision `86f746b36186f0e567729a5c06a8c918caba82a9`.
**Hardware:** 4 × 64 GiB CMP 170HX, driver 610.43.03, kernel 6.8, Ubuntu 22.04.
Detailed receipts, launch scripts, and patches live in
[PixelML/DeepSeek-V4-Flash-Vision-Exp-CMP-170HX](https://github.com/PixelML/DeepSeek-V4-Flash-Vision-Exp-CMP-170HX).

Three runs exist on this checkpoint. The text-only vLLM run and the
vision-enabled vLLM run (Path 3, below) share the same SM80 fork and the
same PP4 + DSpark k=6 recipe; the third, older TP4 reference run is kept
as history. Do not combine numbers across runs without checking which
one produced them.

### Text path: PP4 + DSpark k=6 (benchmark in progress)

**Setup:** SM80 vLLM fork, pipeline parallel size 4 with layer partition
`11,11,11,10`, 16,384 maximum model length, 2,048 maximum batched tokens,
FP8 KV cache, DSpark speculative decoding with `k=6`. Greedy decoding, 400
completion tokens per request, warm engine, token counts from final usage
objects, three repetitions per level.

| Metric | Value |
|---|---:|
| Decode, c=1 | 97.4 tok/s (median of 3; 57.6–123.5) |
| Aggregate, c=4 | 165.5 tok/s (median of 3; 140.3–203.2) |
| Aggregate, c=16 | failed (device-side assert, reproduced twice) |
| Uncached prefill, 2,941 input tokens | 2,352 tok/s warm (362 tok/s first cold prefill) |
| Warm TTFT | 0.394 s |
| Aggregate, c=2 | 103.7 tok/s (median of 3; 96.6–159.2) |
| Aggregate, c=8 | 220.2 tok/s (median of 3; 206.3–232.0) |

The placeholders are filled when the normalized run completes and its receipts
merge in the model repository. Until then this table is not decision-grade.

Full tables, per-request spread, telemetry, and the throughput-vs-concurrency
chart are in the executed notebook:
[notebooks/2026-09-02-deepseek-v4-flash-vision-exp-4card-pp4-vllm.ipynb](../notebooks/2026-09-02-deepseek-v4-flash-vision-exp-4card-pp4-vllm.ipynb).
Raw receipts: [results/2026-09-02-deepseek-v4-flash-vision-exp-4card-pp4-vllm/](../results/2026-09-02-deepseek-v4-flash-vision-exp-4card-pp4-vllm/).

**Earlier run, superseded.** An earlier ladder on the same topology reported
101.21 / 114.68 / 169.65 / 133.95 tok/s aggregate at c=1 / 2 / 4 / 8, with a
c=16 wedge in the speculative draft path. A separate mixed-content single-stream
run reported 59.78 tok/s warm decode, 0.163 s warm TTFT, and 325.5 tok/s
uncached prefill. The two runs used different protocols, and the runtime
source revision was unavailable from the running image. The numbers stay
visible as measured learning, but they are superseded by the normalized run.
Snapshot: [result summary](../results/2026-08-31-deepseek-v4-flash-vision-exp-cmp170hx.md).

### Vision on vLLM, SM80 (Path 3, measured)

**Setup:** the same SM80 vLLM fork and PP4 + DSpark k=6 recipe as the text
path above, with five additional fixes that let the vision path boot (eager
weight-load host-RAM pressure, a missing multimodal-processor plan-API
shim, the processor never returning `input_ids`, a missing
`process_weights_after_loading()` call that left broadcast weights
unfinalized, and a CUDA-graph capture path that nulled `input_ids` on
non-first pipeline ranks). Full detail, commits, and tracebacks are in the
executed notebook's appendix and in
[docs/LESSONS.md](LESSONS.md).

| Metric | Value | Status |
|---|---:|---|
| Functional gates (`/v1/models`, deterministic greedy, image keyword match) | PASS, 10/10 image keyword match | Measured 2026-09-02 |
| Golden corpus, text (20 rows) | 15/20 keyword match, 10/20 exact-match vs. DGX Spark reference | Measured 2026-09-02, known limitation |
| Decode, c=1, text-only | 119 tok/s median of 5 reps (peak 162) aggregate | Measured 2026-09-02; DSpark acceptance variance (0.20-0.83) drives the run-to-run spread |
| Decode, c=2, text-only | 116.6 tok/s aggregate (median of 3) | Measured 2026-09-02 |
| Decode, c=4, text-only | server crashed on rep 3 of 3 | Measured 2026-09-02 |
| Decode, c=8 / c=16, text-only | not measured | Not measured, server stayed down after the c=4 crash |
| Decode, c=1, text+one-image | 45.3 tok/s aggregate (median of 3) | Measured 2026-09-02 |
| Decode, c=2, text+one-image | 78.2 tok/s aggregate (median of 3) | Measured 2026-09-02 |
| Decode, c=4 through c=16, text+one-image | not attempted | Not attempted, given the text-only crash at c=4 |
| Uncached prefill, 2,941 input tokens | 2,352 tok/s warm (918 tok/s first cold prefill) | Measured 2026-09-02 |
| Warm TTFT | 0.386 s | Measured 2026-09-02 |

**The c=4 crash.** During the text-only concurrency ladder, at c=4, rep 3
of 3, the vLLM `EngineCore` process died with `RuntimeError: cancelled` in
the shared-memory broadcast queue (`shm_broadcast.py`, `acquire_read`). All
4 in-flight requests received `HTTP 500`, and the server container exited
on its own (exit code 0). Per the standing operating instruction for this
endpoint, the session did not restart it. It came back up later under
infrastructure outside this session's control; once it answered
`/v1/models` again, the text+image ladder ran clean at c=1 and c=2, and
c=4 and above were deliberately left alone given the crash history at
that level. c=8 and c=16 text-only stayed unmeasured. GPUs stayed at
42-47 C through the crash and after, with no Xid or ECC events.

**Text exact-match gap.** The golden corpus's text rows show a real
correctness gap against the DGX Spark reference (10/20 exact-match, 4/20
`finish_reason` mismatches) that is not a crash or stability signal. Image
correctness is solid (10/10 keyword match). The likely cause is SM80
kernel numerics plus the `dspark` speculative-decode draft model changing
greedy continuations at temperature 0; see
[docs/LESSONS.md](LESSONS.md) for the full discussion.

Full protocol, the chart, and the appendix are in the executed notebook:
[notebooks/2026-09-02-deepseek-v4-flash-vision-exp-4card-vision-pp4-vllm.ipynb](../notebooks/2026-09-02-deepseek-v4-flash-vision-exp-4card-vision-pp4-vllm.ipynb).
Raw receipts: [results/2026-09-02-deepseek-v4-flash-vision-exp-4card-vision-pp4-vllm/](../results/2026-09-02-deepseek-v4-flash-vision-exp-4card-vision-pp4-vllm/).

### Reproducibility and power cap (2026-09-02)

A follow-up run checked whether the 163.1 tok/s c=1 figure above holds up
under more reps, and whether raising the per-card power cap from 180 W to
250 W changes decode throughput. Same server, same PP4 + DSpark k=6 recipe,
text-only prompts. Two measurement protocols ran side by side at each
concurrency level: **ours** (our 2,941-token fixture prompt, 400-token
non-streaming completions, `aggregate_tok_s = total_completion_tokens /
wall_s`) and **mia** (MiaAI-style: a fresh 256-token prompt per request,
128-token forced streaming decode, decode tok/s measured after the first
token). Reps: warmup(1) + 5 at c=1/c=2, warmup(1) + 3 at c=4/c=8, one
attempt at c=16. Tokens are read from the API's final `usage` object in
both protocols.

![power-cap reproducibility chart](../assets/charts/2026-09-02-deepseek-v4-flash-vision-exp-4card-repro-power.png)

| Level | Protocol | 180 W median (min-max) | 250 W median (min-max) |
|---|---|---:|---:|
| C1 | ours (2,941-tok fixture) | 118.95 (48.5-161.7) | 120.42 (86.9-154.7) |
| C1 | mia (256-tok, decode-only) | 134.67 (57.8-141.0) | 138.10 (79.0-145.6) |
| C2 | ours | 176.59 (71.4-190.3) | 158.75 (102.3-201.3) |
| C2 | mia | 235.83 (141.0-239.4) | 241.38 (177.2-267.8) |
| C4 | ours | 207.59 (124.5-290.7) | crashed on warmup |
| C4 | mia | 363.51 (328.5-402.0) | crashed on warmup |
| C8 | ours | 1/2 reps succeeded (193.46 tok/s), then crashed | crashed on warmup |
| C16 | any | wedged, server already down | wedged, same |

**The 163 tok/s figure: reproduced as a peak, not as a stable median.** The
prior figure was a median of 3 reps at 163.1 tok/s. This run's same
protocol, 5 reps, put the 180 W median at 118.95 tok/s — the top of this
run's range (161.7) sits within 1% of the old median, but the 5-rep median
sits about 27% below it. C1 aggregate tok/s on this recipe swings roughly
50-180 tok/s run to run. Draft-acceptance ratio (DSpark, accepted / draft
tokens) swings from about 0.20 to 0.83 across reps, and the low-ratio reps
are the same reps with the lowest tok/s — that is the main source of the
spread, not the power cap. **Anyone quoting a single C1 number for this
recipe should quote 119 tok/s median of 5 reps (peak 162), not 163.**

**250 W: no measurable throughput gain.** At C1/C2 — the only levels both
power caps completed cleanly — 250 W bought +1% to +5% on most lanes, well
inside the run-to-run spread above (one lane, C2 ours, showed -10%, likely
the same noise in the other direction). Measured active-load power (4-card
total, C2 ours burst): 414.8 W at the 180 W cap versus 428.8 W at the
250 W cap, only +3.4% more power drawn — this decode workload at
concurrency <= 2 is latency-bound, not power-bound, so the higher cap is
never actually pushed against. Tokens per Wh at C1/C2 came out flat to
worse at 250 W. 180 W is kept as the standing default; whether 250 W helps
at c=4+ is untested, because both arms lost the server to the crash below
before reaching that concurrency cleanly.

**Concurrency ceiling, both arms.** 180 W stayed up through c=4 and crashed
mid-c=8 (`EngineCore`, `shm_broadcast.acquire_read`, `RuntimeError:
cancelled`); 250 W crashed earlier, at c=4 on warmup, same error signature.
Both crashes happened with GPUs at 41-58 C core / 47-63 C memory, well
under the 80 C / 85 C stop thresholds — not a thermal event. One data point
is not enough to say the 250 W cap causes the earlier crash, but it is the
only variable that changed between the two arms, so it is flagged for a
future run. Read this together as: **stable through c=2 on both arms;
c=4 is a coin flip depending on power cap; every arm is down by c=8.**
Tracked, not fixed.

**Harness telemetry bug (disclosed).** The continuous 1 Hz power/clock/temp
sampler queried the wrong `nvidia-smi` field name for this run and produced
empty CSVs for both arms; every sample failed and was dropped instead of
raising. Fixed in the harness after the fact. In its place: manual 60 s
`nvidia-smi` checks during both live runs enforced the 250 W stop condition
in real time (max observed 58 C core / 63 C memory, no stop triggered), and
two short supplementary C2 bursts with working telemetry produced the
power/tok-per-Wh figures above. 180 W was restored and verified on all 4
cards at the end of the run.

Full receipts, per-rep numbers, and the chart source:
[results/2026-09-02-deepseek-v4-flash-vision-exp-4card-repro-power/](../results/2026-09-02-deepseek-v4-flash-vision-exp-4card-repro-power/).

### Vision-correctness milestone (history)

**Result:** the first real-image inference of this checkpoint on Ampere (SM80)
hardware. The runtime is the reference TP4 (tensor parallel 4) implementation
plus SM80 fallback patches. The server passed `/v1/models`, a deterministic
text request, a real 64 × 64 gradient-image request (the model named the
gradient colors, which appear nowhere in the prompt), and no-image and
wrong-image controls.

SM80 fallback patches on the reference path:

- block-scale broadcast fix for the FP8 block-scaled weights;
- pure-torch Sylvester Hadamard transform in place of the CUDA
  `fast_hadamard_transform` extension (exactness checked: `H @ H.T = n * I`);
- sinkhorn layout fix in the hyper-connection split fallback (flat
  `pre | post | comb` layout instead of an `(m, m+2)` grid);
- FP4 dequant to BF16 with a BF16 GEMM fallback for linear layers, because
  the tilelang FP8 × FP4 GEMM raises a device assert on SM80 (it requires
  SM89 FP8 MMA); the vision tower runs BF16 SDPA.

| Metric (TP4 reference runtime, NVMe-staged weights) | Value |
|---|---:|
| Decode, c=1, greedy 401 tokens, 3 reps | 0.88–0.93 tok/s (about 0.9 tok/s) |
| Wall time per 401-token completion | 431–454 s |
| Prefill, 512 input tokens | 8.7–9.8 s wall |
| Prefill, 256 input tokens | 7.4–7.5 s wall |
| TTFT proxy, 3 reps | 2.05–2.08 s |
| Single-request prefill, ≥ ~1,024 tokens | OOM (7.8–11.5 GiB sparse-attention allocation against 2–7 GiB free) |
| Weights resident per card | about 44.4 GiB |

**This is correctness evidence, not a performance result.** The reference
runtime serves one request at a time, does not stream, has no speculative
decoding, and dequantizes to BF16 on the fly. Its decode rate says nothing
about what the vLLM text path can reach. Do not place 0.9 tok/s beside any
other row on this page. This milestone predates Path 3 and is kept as
history; the vLLM-served vision benchmark is the section above.

### SM80 compatibility gaps in the upstream Vision vLLM path (route not taken)

The pinned upstream Vision vLLM source assumes SM90-class kernels in several
places. Each gap below stopped a four-rank PP4 boot at a different stage,
on the pinned reference Vision head (Route B), a different code path from
the SM80 text-path fork that Path 3 (above) later reverse-ported vision
onto successfully. The gaps were found one at a time, in this order,
because each one only appears after the previous one is fixed.

| # | Stage | Failure | Root cause | Status |
|---|---|---|---|---|
| 0 | Weight load | Workers killed by the host OOM killer at 7 of 48 shards, no traceback | The eager safetensors load strategy reads each whole shard into host RAM; 4 ranks × concurrent whole-shard reads exhausted 94 GiB of host RAM | Fixed: drop the eager strategy and use streaming `safe_open` |
| 1 | KV-cache profiling | `RuntimeError: DeepGEMM backend is unavailable` on the first pipeline rank | The MHC broadcast path calls the DeepGEMM TF32 prenorm GEMM unconditionally; upstream gates the fallback on package presence, not on architecture support | Fixed: Triton fallback, selected with an architecture-aware predicate (`is_deep_gemm_supported()`) |
| 2 | Attention profiling | Triton compile error `type fp8e4nv not supported in this architecture` | The fused inverse-RoPE FP8 quantization kernel for `o_proj` stores `fp8e4nv`, which this Triton build cannot emit for sm_80 | Fixed: torch BF16 fallback, gated on compute capability < 9 |
| 3 | KV-cache warmup | NVVM backend compilation failed for target sm_80 | The CuteDSL `fused_indexer_q` RoPE + FP8 quantization kernel does not compile for sm_80; the Triton alternative also stores `fp8e4nv` | Fixed: pure-torch fallback that reproduces the Triton numerics (GPT-J interleaved RoPE, power-of-two per-token scales); SM90+ path unchanged |
| 4 | First multimodal request | `vision MoE routing requires input_ids` under pipeline parallel | Structural: the vision MoE router reads `input_ids` to route image tokens, and non-first pipeline ranks receive hidden states only, never `input_ids` | Unresolved. The route is frozen; image requests are not served on the PP4 vLLM path |

Gaps 1–3 are capability-gated so that the SM90+ path is byte-identical. Gap 4
stopped Route B for good; it is why the TP4 reference runtime carried the
vision-correctness milestone until Path 3 (a separate fork with its own
`requires_raw_input_tokens` handling, see the section above and
[docs/LESSONS.md](LESSONS.md)) solved the equivalent problem on the SM80
vLLM path.

### Negative results, four cards

- **The reference TP4 runtime is batch 1.** It is not a serving engine. No
  concurrency ladder was run on it, and none should be.
- **Shared-storage load is slow.** The checkpoint streamed from NFS at about
  31 MiB/s aggregate. A cold start took about 30–45 minutes of weight loading
  before profiling and graph capture began. Staging the weights on local NVMe
  removed this cost.
- **2,941-token prefill OOM on the reference TP4 path.** With about 44.4 GiB
  of weights per card, the sparse-attention fallback needs 6.8 GiB per rank
  for a 2,941-token request and 7.8 GiB for a 2,048-token request. Both
  exceeded the free memory. Reliable single-request prefill on this path is
  below about 1,024 tokens.
- **NVRM VA-space corruption after an OOM kill storm.** After the four ranks
  were killed mid-prefill, the kernel log showed NVRM assertion failures on
  all four GPUs, and CUDA initialization failed host-wide
  (`CUDA_ERROR_NO_DEVICE`). ECC and retired-page counters stayed clean.
  Reloading `nvidia_uvm` alone did not help. A full `rmmod nvidia_uvm nvidia`
  and `modprobe nvidia nvidia_uvm` sequence restored the devices without a VM
  reboot. Treat this as a driver-state hazard whenever a multi-rank OOM
  occurs.
- **Only one PP4 partition boots.** Layer partitions `12,12,12,7` and
  `12,12,11,8` failed before serving traffic (exit 137 and a first-request
  device-side assert). `11,11,11,10` is the only stable partition found on
  this checkpoint.

### Cross-platform context: two-node DGX Spark

The same checkpoint at the same revision runs on a two-node DGX Spark kit
(GB10, vLLM, TP=2, `fp8_ds_mla` KV cache). Published there (merged evidence): c=1 36.9 tok/s, c=6 112.7 tok/s
aggregate, uncached prefill 1,789 tok/s, streaming TTFT 0.239 s, vision PASS.
A later normalized run on the 2,941-token / 400-token protocol (c=1 48.7,
c=16 106.8 aggregate) is in that repository's open PR and is not yet merged. Results and
receipts: [PixelML/DeepSeek-V4-Flash-Vision-Exp-DGX-Spark](https://github.com/PixelML/DeepSeek-V4-Flash-Vision-Exp-DGX-Spark).

This is context, not a head-to-head comparison. The platforms differ in
runtime revision, parallelism, memory budget, interconnect, and power. The
DGX Spark path serves images through upstream vLLM; the CMP path does not.

### Cross-platform: 4x CMP 170HX vs 2x DGX Spark

Same checkpoint, same date, two purpose-built runs: one on the four-card
CMP 170HX rig at PP4 + DSpark k=6, one on a two-node DGX Spark kit at TP=2.
Both used the same protocol: greedy decoding, 400 completion tokens,
`ignore_eos`, one warmup plus three reps per concurrency level, tokens
counted from the final `usage` object. Full receipts, raw power logs, and
the chart script are in
[results/2026-09-02-cross-platform-cost-watt/](../results/2026-09-02-cross-platform-cost-watt/).

| Concurrency | CMP 170HX tok/s | CMP 170HX tok/Wh | DGX Spark tok/s | DGX Spark tok/Wh |
|---|---|---|---|---|
| 1 | 97.4 | 681 | 37.7 | 1,862 |
| 2 | 103.7 | 966 | 48.4 | 2,179 |
| 4 | 165.5 | 1,151 | 73.5 | 3,002 |
| 8 | 220.2 | 1,457 | 81.1 | 3,172 |

At c=8, the CMP rig moves more tokens per second, but the Spark nodes move
more tokens per watt-hour. The CMP 170HX draws four cards at up to 180 W
each; the DGX Spark reading is GPU power only, so it undercounts the rest
of the node and should be read as a lower bound.

Cost tells a third story. At an assumed $8,300 for four CMP 170HX cards
plus a host, and $8,000 for two DGX Spark units, amortized over three years
at 50% utilization:

| Platform (c=8) | Amortized hardware | Energy @ $0.15/kWh | Energy @ $0.30/kWh | Total @ $0.15/kWh |
|---|---|---|---|---|
| 4x CMP 170HX | $0.80 / M tok | $0.10 / M tok | $0.21 / M tok | $0.90 / M tok |
| 2x DGX Spark | $2.09 / M tok | $0.05 / M tok | $0.09 / M tok | $2.13 / M tok |

The CMP rig wins on cost per token because it moves more tokens per
second, and the hardware cost is split across more of them. The Spark
nodes win on power efficiency because GB10's unified memory draws far less
than four discrete GPUs. Neither number is free of assumptions: hardware
prices, electricity rate, and the three-year/50%-utilization lifetime are
all inputs we chose, not measurements. Throughput and GPU power are
measured; everything downstream of them is a model.

![Tokens per Wh and dollars per million tokens, 4x CMP 170HX vs 2x DGX Spark](../assets/charts/2026-09-02-cross-platform-cmp170hx-vs-dgxspark.png)

**Three-line summary:** At c=8, 4x CMP 170HX serves DeepSeek-V4-Flash-Vision-Exp
at 220 tok/s for about $0.90 per million output tokens; 2x DGX Spark serves
the same checkpoint at 81 tok/s for about $2.13 per million, using roughly
half the power per token. Pick the CMP rig for throughput per dollar, and
the Spark nodes for throughput per watt.

### Credits

The SM80 vLLM fork, the DSA/MTP kernels, and the four-card reference recipe
come from [allover326/vllm-dsa-mtp-sm80](https://github.com/allover326/vllm-dsa-mtp-sm80)
and [allover326/deepseek-v4-cmp170hx](https://github.com/allover326/deepseek-v4-cmp170hx).
The SM80 fallback patches above extend that work. The three-card baseline
is [PixelML/DeepSeek-V4-Flash-0731-CMP-170HX](https://github.com/PixelML/DeepSeek-V4-Flash-0731-CMP-170HX)
(83.3 tok/s aggregate decode, PP3, DSpark k=5).

## Interconnect: GPU-to-GPU copies and all-reduce without P2P, three cards behind PLX switches (measured 2026-10-01)

Three memory-unlocked cards at Gen2 x16, two behind one PLX PEX 8747 switch and one behind a second, bare metal, no BAR1-P2P driver patches. `cuDeviceCanAccessPeer` is 0 on all six ordered pairs, so the driver stages every GPU-to-GPU copy through host memory: 6.21–6.30 GB/s at 256 MiB (single-card D2H 6.68 GB/s), 22 µs at 4 KiB, identical same-switch and cross-switch. NCCL picks SHM: two-GPU all-reduce 3.69 GB/s (same switch) and 3.85 GB/s (cross switch) bus bandwidth at 256 MiB, 120–145 µs at 8 KiB. On hosts where cards share a switch, the unlock's concurrent BAR1 resize must be serialized (patch in the bundle). Evidence: [results/2026-10-01-cmp170hx-3card-p2p-plx](../results/2026-10-01-cmp170hx-3card-p2p-plx/README.md) · [notebook](../notebooks/2026-10-01-cmp170hx-3card-p2p-plx-cuda.ipynb).
## Qwen3.8-27B W4A16, TP1 vs TP2 without P2P, vLLM sm80 (measured 2026-10-01)

Stock `dbirks/Qwen3.8-27B-W4A16-AutoRound` on the club SM80 vLLM image, 180 W, Gen2 x16 behind PLX switches, no P2P (NCCL SHM; vLLM uses PYNCCL only). Recipe suite (`live_benchmark.py`), prefix cache off. Decode256: TP1 54.0, TP2 72.0 (same switch) / 71.9 (cross switch), TP2 + MTP k=3 103.5 tok/s. Prefill at 6,603 tokens: 1,914 (TP1) vs 1,695–1,736 (TP2) tok/s. Aggregate at c=16: 546 (TP1), 530–535 (TP2), 385 (TP2 + MTP). TP2 buys single-stream latency and 2.5x the KV cache, not throughput. Not comparable to the DFlash2 recipe. Evidence: [results/2026-10-01-qwen3.8-27b-w4a16-2card-tp2-vllm](../results/2026-10-01-qwen3.8-27b-w4a16-2card-tp2-vllm/README.md) · [notebook](../notebooks/2026-10-01-qwen3.8-27b-w4a16-2card-tp2-vllm.ipynb).
## MiMo-V2.6-Flash-RL PP3 re-run, Gen2 x16 behind PLX switches (measured 2026-10-01)

Same image, patches and protocol as the 2026-09-24 x16 re-run, on three cards at Gen2 x16 behind two PLX switches, bare metal, no P2P, 180 W. P1 greedy c=1: PP3 74.6 (prior 75.5), PP3 + MTP k=2 113.8 (117.7) tok/s; aggregate c=32: 450 (455) and 518 (561); uncached prefill 4,107 / 4,082 tok/s at ~20.3k tokens; gates 4/4. Doubling the link rate does not move PP decode. Evidence: [results/2026-10-01-mimo-v2.6-flash-3card-pp3-vllm](../results/2026-10-01-mimo-v2.6-flash-3card-pp3-vllm/README.md) · [notebook](../notebooks/2026-10-01-mimo-v2.6-flash-3card-pp3-vllm.ipynb).

## Interconnect: static-BAR1 P2P on four cards behind PLX switches (measured 2026-10-01)

Four memory-unlocked cards at Gen2 x16, two per PLX PEX 8747 switch, both switches on one Broadwell socket, bare metal (plus one LXC run), 180 W. Driver: upstream cmpunlocker + serialized BAR1 resize + the four BAR1-P2P patches from admunch888/cmpunlocker, `RMForceStaticBar1=1;RMPcieP2PType=1`. Two cards behind one switch only get their 64 GiB BAR1 with a hand-programmed layout (each 32 MiB BAR3 placed below its 64 GiB-aligned BAR1) applied before the driver loads and adopted via kexec. Results: peer access and keyed 256 MiB copies pass on all 12 ordered pairs at 5.79 GB/s; latency 16 / 25 / 194 µs at 4 KiB / 64 KiB / 1 MiB vs 22 / 41 / 343 µs host-staged; above 16 MiB staged is ~8% faster. NCCL 2-GPU same-switch all-reduce busbw 3.7 → 4.8 GB/s (P2P/CUMEM). Qwen3.8-27B TP2 c=1 decode +11% (+14% with MTP k=3), prefill ±2%. GLM-5.3-Flash TP4 (Morrowmake recipe 1.6.0, DFlash2): P2P on 293/229/154 tok/s single user vs P2P off 396/306/193 — the host-staged all-reduce wins on this path; P2P off matches the recipe's published P2P-off table. Notebook: [notebooks/2026-10-01-cmp170hx-4card-bar1-p2p-plx-cuda.ipynb](../notebooks/2026-10-01-cmp170hx-4card-bar1-p2p-plx-cuda.ipynb).

## GLM-5.3-Flash TP4: 74 SMs, equalised HBM clock, power-cap sweep (measured 2026-10-02)

Same host, recipe (Morrowmake 1.6.0, P2P off + replicated embedding) and protocol as the 2026-10-01 TP4 result. 74 SMs (cmpunlocker `6c442ee`), two cards raised from HBM NDIV 54 (1,458 MHz, VBIOS `92.00.67.00.01`) to NDIV 64 (1,728 MHz) after a hot 170tune gate. At 150 W: 418.0 / 309.9 / 214.1 tok/s single-user and 816.5 / 729.0 / 552.7 at eight users (+5.8 to +6.3% / +3.1 to +3.8% vs mixed HBM; step 19.5 → 18.4 ms, same acceptance). Power-cap sweep (live): 140 W 412.7 / 814.2 tok/s at 537 W busy GPU power (default now); 110 W 1.62 eight-user tok/s per GPU watt (peak) vs 1.40 at 150 W; 165 W +0.1–1.1% with HBM 82–83 °C. Copy-drafts A/B on the PixelML/sm80vllm fork (local build, unpublished): edit reply +37% (byte-identical), general decode −0.3 to −2.2%. SM VF offset +200 @ 1,410 MHz at 140 W: +0.6% and −6 W, within noise; only the two 300 W VBIOS cards accept an offset (the 250 W VBIOS exposes a [0..0] range). Evidence: [results/2026-10-02-glm-5.3-flash-4card-tp4-plx-sm74-hbm-power](../results/2026-10-02-glm-5.3-flash-4card-tp4-plx-sm74-hbm-power/README.md) · [notebook](../notebooks/2026-10-02-glm-5.3-flash-4card-tp4-sm74-hbm-power-vllm.ipynb).

## Negative results matter

### GLM-5.3-Flash NVFP4

**Compatibility result, not a performance result:** the published NVFP4 artifact targets an SM121 runtime path and is not directly compatible with the SM80 CMP 170HX. An AWQ INT4 alternative was measured at about 198.1 GiB of safetensors, or roughly 66 GiB per card under simple three-way sharding before runtime/KV overhead, so it does not fit 3 × 64 GiB as-is.

Do not advertise a throughput number until a compatible model format, runtime path, and memory plan are demonstrated.

## Measurement rules

Every submitted result must include:

- exact model repository + revision and quantization;
- runtime image/commit, CUDA, driver, kernel, and launch command;
- card count, parallelism, PCIe topology, power limit, peak draw, and temperatures;
- input/output tokens, concurrency, batch size, context length, warmup, and sample count;
- raw redacted output and an explanation of the metric calculation.

For server-sent-event APIs, count generated tokens from the final `usage.completion_tokens`. Counting stream events produced incorrect results in an earlier harness because events are not tokens.

Rows marked `pending evidence repair` are restored to full decision-grade status only when the owning model repository merges the sanitized receipt chain, and the README scoreboard is updated in the same workflow.

Use the template in [results/README.md](../results/README.md).
