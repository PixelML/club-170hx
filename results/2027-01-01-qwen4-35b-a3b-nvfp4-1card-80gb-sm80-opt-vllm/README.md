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

## Same stack in VMs: 140 W, PCIe Gen1, up to 4 cards (measured 2027-01-02)

**One 80 GB card in a VM gives 209 tok/s code for 1 user and 1,199 tok/s for 16 users at 140 W. Four cards at once, each with its own copy, hold 3,516 tok/s for 3 minutes.** The image, engine patch and model are the same as above. The driver runs in the guest, so the host needs no NVIDIA driver and no BAR1 change.

![Qwen4 in VMs at 140 W](../../assets/charts/2027-01-02-qwen4-35b-a3b-nvfp4-1card-80gb-vm-140w.png)

### 140 W in a VM against 180 W on the host

Same script, same prompts ([`bench_1card.py`](../../results/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm/harness/bench_1card.py)). One card loaded, the other cards idle. All values are tok/s, median of 3 runs for 1 user and 2 runs for 16 users; prefill is the mean of 2.

| Test | 180 W, host, Gen3 | 140 W, VM, Gen1 | Change |
|---|---:|---:|---:|
| JSON, 1 user | 248 | **224** | -10% |
| Code, 1 user | 237 | **209** | -12% |
| Prose, 1 user | 189 | **167** | -12% |
| JSON, 16 users | 1,397 | **1,295** | -7% |
| Code, 16 users | 1,619 | **1,199** | -26% |
| Prose, 16 users | 1,380 | **1,009** | -27% |
| Prefill, 7,645 tokens | 12,819 | **9,013** | -30% |
| Prefill, 31,344 tokens | 11,608 | **8,174** | -30% |

The 180 W JSON value for 16 users includes one slow warm-up run (1,053 and 1,742 tok/s), so the real gap there is larger than the table shows. The two runs differ in more than power: PCIe link, VM, physical card, and `--gpu-memory-utilization` (0.95 and 0.93). **Inferred:** most of the loss at 16 users comes from the power limit, because the GPU clock drops far below its 1,410 MHz maximum under load.

### All four cards

| Card | SMs | Code, 1 user | Code, 16 users | Prefill, long | Answers, image | 4 cards at once, 16 users each | Peak core / memory |
|---|---:|---:|---:|---:|---|---:|---:|
| A | 126 | 209 | 1,199 | 8,174 | 5/5, pass | 855 | 76 / 84 °C |
| B | 126 | 213 | 1,300 | 8,937 | 5/5, pass | 916 | 72 / 80 °C |
| C | 112 | not run | not run | not run | 3/3 in the load test | 874 | 76 / 79 °C |
| D | 110 | 215 | 1,267 | 8,691 | 5/5, pass | 871 | 67 / 75 °C |

- Columns 3 to 6 are the script above, one card at a time. Card C was in use by another test, so this script did not run on it. The last two columns are [`harness/load_cards.py`](../../results/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm/vm-140w/harness/load_cards.py): code + story prompts, 16 users per card, about 175 s, whole-request timing. Do not compare the two groups.
- All 4 cards passed a memory test: 78.25 GiB, 2 rounds, 0 bad words. 0 Xid and 0 driver assertions in all guests.
- Cards B and D share one VM. Cards A and C have one VM each. There is no P2P, and each card runs its own copy of the model.
- **Heat:** card A reached 84 °C memory, 1 °C under the repository stop limit, with the chassis fans at 100%. The curve was flat in the last minute. Longer load is not tested.

### First quick test, card A

This client counts the whole request time, prompt included.

| Check | Result |
|---|---:|
| Code, 1 user | 205 and 203 tok/s |
| Story, 1 user | 143 and 146 tok/s |
| Code + story, 16 users, 1 burst | 910 tok/s |
| Story, 16 users, 62 s | 791 tok/s |
| 37,598-token prompt | correct value found, 4.6 s for the whole request |
| KV cache at 262,144 context | 1,130,621 tokens (4.31x) |
| Host to card copy | 3.29 GB/s in, 3.35 GB/s out |

Image input: the first answer in this test left out the text that we asked for. All later image checks passed on all four cards.

### Why the stock patch fails in a VM

The [published 80 GB driver patch](../../results/2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p/driver/cmp170hx-615.71.09-80gb-bar1-p2p.patch) always sets the card's BAR1 reset size to 64 GB or more. A VM normally sees a 64 MB BAR1. After the driver resets the card, the card answers on 64 GB of addresses and covers its own BAR3. The driver's BAR2 self-test then reads `0xffffffff` and the start fails.

[`0001-cmp-small-bar1-passthrough.patch`](../../results/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm/vm-140w/driver/0001-cmp-small-bar1-passthrough.patch) keeps the stock size when BAR1 is smaller than 64 GB. The next load passed. P2P between cards needs the large BAR1, so this route has no P2P.

**WARNING: if the driver start fails in the guest, do not run `rmmod`. Shut the VM down cleanly.** In our failed try, `rmmod` crashed the guest kernel. That card then kept a write-protected boot register. A full power cycle of the host cleared it, and the card (card D) passed every test after that. The host did not crash. A clean VM shutdown with the driver loaded did not lock any card (3 of 3).

### Pins for this run

| Input | Pin |
|---|---|
| Image, engine patch, model | Same as the 180 W run |
| Server arguments | [`harness/serve-args.txt`](../../results/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm/vm-140w/harness/serve-args.txt) |
| Driver source | NVIDIA open kernel modules `615.71.09`, archive sha256 `caf48cda7d5fe7374d1d24ca4a90efb4dc783eefabfad5fa4b64fdc24213b62a`, built with [`driver/build-guest.sh`](../../results/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm/vm-140w/driver/build-guest.sh) |
| Driver patch 1 | `cmp170hx-615.71.09-80gb-bar1-p2p.patch`, sha256 `c5995c7e80e3458b86d64bff66a31f46d7b0ed52f07b588dcbd4fa7938039215`, GPL-2.0 |
| Driver patch 2 | `0001-cmp-small-bar1-passthrough.patch`, sha256 `41d24933ab63ac5b36aa34a7b784b905b4dcb9a7601fb003ec16ab534a7af352`, GPL-2.0 |
| Driver user space | `NVIDIA-Linux-x86_64-615.71.09.run`, sha256 `cdceed22bbeb61248d1a6deabc2596673e3a6501698ee71ac8d2fdc28f3b70fe` |
| Guest | Ubuntu 24.04, kernel `6.8.0-155-generic`, gcc 13.3.0, `q35`, SeaBIOS. Benchmark: 24 GB RAM per one-card VM, 40 GB for the two-card VM. Quick test: 8 vCPU, 32 GB |
| Host | Linux `7.0.2-6-pve`, QEMU `11.0.0`, card on `vfio-pci`, `pcie=1` |
| Cards | 80 GB unlock, 126 / 126 / 112 / 110 SMs, vBIOS `92.00.67.00.01` (card D: `92.00.6D.00.0A`), 1,728 MHz memory, PCIe Gen1 x16, 140 W |
| Card check image | `docker.io/pytorch/pytorch@sha256:bfbb4a2b4fdba0fefdb428ea737e626d61bb3daf74a16e1ff935bdb03aa7c3f0` |

### Reproduce in a VM

Needs one card with the 80 GB unlock, alone in its IOMMU group, and forced airflow. Run these steps in the guest:

```bash
# from the root of this repository
V=$PWD/results/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm/vm-140w
mkdir -p ~/drv && cd ~/drv && bash $V/driver/build-guest.sh
K=$(uname -r); O=$PWD/open-gpu-kernel-modules-615.71.09/kernel-open

# user space only, no kernel modules from the installer
curl -LO --fail https://us.download.nvidia.com/XFree86/Linux-x86_64/615.71.09/NVIDIA-Linux-x86_64-615.71.09.run
echo "cdceed22bbeb61248d1a6deabc2596673e3a6501698ee71ac8d2fdc28f3b70fe  NVIDIA-Linux-x86_64-615.71.09.run" | sha256sum -c
sudo sh NVIDIA-Linux-x86_64-615.71.09.run --silent --no-kernel-modules --no-x-check --no-nouveau-check --no-opengl-files --no-questions --ui=none

# one start attempt only, no automatic load at boot
sudo install -D -m644 -t /lib/modules/$K/updates/cmp $O/nvidia.ko $O/nvidia-uvm.ko $O/nvidia-modeset.ko $O/nvidia-drm.ko
echo 'options nvidia NVreg_RegistryDwords="RmGspBootRetryAttempts=1"' | sudo tee /etc/modprobe.d/cmp-nvidia.conf
echo 'install nvidia /bin/false' | sudo tee /etc/modprobe.d/zz-cmp-hold.conf
sudo depmod $K

sudo modprobe --ignore-install nvidia && sudo modprobe nvidia_uvm
sudo dmesg | grep "CMP BAR1"          # must say: small window, stock size kept
sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 140
```

Then start the server with the launch script of the 180 W run and `MEM_UTIL=0.93`. The raw arguments of this run are in `harness/serve-args.txt`.

### Limits of this run

- One night. The longest load was about 3 minutes. No GSM8K, no video input, no 1M context.
- The word in the test image was our host name. It is masked in the receipt and changed in the published client.
- We checked that patch 1 + patch 2 on the stock archive give the same source as the build that ran: 3,914 files, 0 differences. `build-guest.sh` itself did not run. Our guest build used a core object that was built before from the same source.
- The benchmark script has no API key option. We added the key with [`harness/run_bench_with_key.py`](../../results/2027-01-01-qwen4-35b-a3b-nvfp4-1card-80gb-sm80-opt-vllm/vm-140w/harness/run_bench_with_key.py) and did not change the script.
- Not tested: automatic driver load at guest boot. After each guest start, load the driver by hand.
- **Missing pin:** the `cmp170hx-8gb-vfi-tools` commit used for the 80 GB card unlock was not recorded.

## Credits

- **Qwen Team** ([@QwenLM](https://github.com/QwenLM)) authored [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0).
- **RadixArk** ([@RadixArk](https://huggingface.co/RadixArk)) authored [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (`7d83fac3c8f038eebf69d6373e332853fb5001a7`, Apache-2.0).
- **vLLM Team** ([@vllm-project](https://github.com/vllm-project)) authored vLLM Qwen4Exp, Humming MoE, and container `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (Apache-2.0).
- **Thien Tran** ([@gau-nernst](https://github.com/gau-nernst)) authored the Triton low-M BF16 GEMM (`vllm-project/vllm#69168`).
- **Amogh Munikote** ([@amoghmunikote](https://github.com/amoghmunikote)) authored [cmpunlocker](https://github.com/amoghmunikote/cmpunlocker) (`88e39ce67488796b2c6c716fe8f9b4e6e943a55e`); **Cachenetics** ([@cachenetics](https://github.com/cachenetics)) authored `170tune`; **darkmaniac7** ([@darkmaniac7](https://github.com/darkmaniac7)) authored [cmp170hx-8gb-vfi-tools](https://github.com/darkmaniac7/cmp170hx-8gb-vfi-tools).
