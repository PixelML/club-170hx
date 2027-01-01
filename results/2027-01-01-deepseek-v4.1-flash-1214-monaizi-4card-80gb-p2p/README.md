# DeepSeek-V4.1-Flash-1214 on 4x CMP 170HX 80 GB, MoNaiZi 1.1.2, P2P on

Status: measured
Date: 2027-01-01

| Metric | Measured |
|---|---|
| Decode, 1 user | **400 tok/s** counting, **355 tok/s** code, 133 tok/s story |
| Best total | **1,382 tok/s**, 32 users, code (645–717 with mixed prompts) |
| Prefill | 6,206 tok/s at 83K tokens, 3,327–5,012 at 6.7K |
| Time to first token | 1.34–2.01 s at 6.7K tokens, 13.43 s at 83K |

![Decode, total output and prefill](../../assets/charts/2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p.png)

Notebook: [`notebooks/2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p.ipynb`](../../notebooks/2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p.ipynb)

## P2P above 64 GiB

**The problem.** P2P copies were correct up to 62 GiB and lost above 64 GiB, with no error in the log.

**The cause (measured).** Every driver load resets the card. The reset puts the BAR1 size register (PCI config `0xbc0`) back from 128 GB to 64 GB. Linux and the PCIe bridges still use 128 GB. An address above 64 GiB then reaches no card.

**The fix (measured).** After the driver load, write size 17 (128 GB) back to `0xbc0` on each card (`tools/rebar.py set`). Memory decode is off for about 20 µs during the write. Repeat it after every driver load or card reset.

**The driver patch.** It uses the PCI size for BAR1, so static BAR1 turns on without `RMForceStaticBar1`. It refuses the old mailbox path when no mailbox exists, and it reports P2P as unsupported in that case.

**The proof.** `tools/p2p_gate.py` passed: 12 directions, 1 and 64 MiB blocks, at 0, 32, 62 and 66 GiB and at the end of the buffer. Every byte matched, and a 64 GiB pattern in host memory did not change. Do not use `nvidia-smi topo -p2p` as proof: this patch set forces its answer.

> **WARNING: data loss.** A wrong P2P address can write into host memory. Our first try, before this fix, crashed the host kernel while the model loaded. Run the steps with no writable file system mounted (we used a system that runs only from RAM) until the gate passes. Back up first. You do this at your own risk.

## Results

| Users | Prompt | Total tok/s |
|---:|---|---:|
| 1 | count 1-400 | 306–400 (decode) |
| 1 | code | 341–364 (decode) |
| 2 | mixed | 246 |
| 4 | mixed | 250 |
| 8 | mixed | 385–419 |
| 16 | mixed | 505–575 |
| 32 | mixed | 645–717 |
| 8 | code | 887–930 |
| 32 | code | 1,352–1,382 |
| 8 | count 1-400 | 1,234 |

Max 77 °C core and 83 °C memory. Answers 5/5 three times.

| | This run | MoNaiZi README (community-reported) | Our vLLM run, 2026-12-31 |
|---|---:|---:|---:|
| Setup | 140 W, Gen2, P2P | 250 W TDP cards, Gen4, P2P | 180 W, Gen3, no P2P |
| 1 user, structured | 400 | 424 | 311 |
| 1 user, code | 355 | 273 | 226 |
| 8 users, code | 887–930 | 744 | 381 |
| 32 users | 1,352–1,382 (code) | 1,375 | not run |
| Prefill, about 64K | 6,206 (83K) | 19,093 | not run |

Different prompts, power and links, so this is orientation and not a controlled comparison. Prefill is about 3x below the MoNaiZi README. The likely reason is the slower PCIe link and the lower power (inferred, not tested).

## Pins

| Input | Pin |
|---|---|
| Engine | [`ZackO2o/MoNaiZi-170HX`](https://github.com/ZackO2o/MoNaiZi-170HX/tree/05327f935733af48208277a4dad58c42d9a581bd) at `05327f935733af48208277a4dad58c42d9a581bd` (v1.1.2), licence MITNC-1.0. Binary compiled from this commit: rustc 1.101.0, g++ 14.2.0, CUDA 12.8 (V12.8.93) |
| CUDA libraries at run time | PyPI wheels `nvidia-cublas-cu12==12.9.3.13`, `nvidia-cuda-runtime-cu12==12.9.79` |
| Model | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) at `1589ebaad349c28fa53ee02584ff0b48c1728522`, MIT, original weights, 48 shards |
| Driver | NVIDIA open kernel modules `615.71.09` (source archive sha256 `caf48cda7d5fe7374d1d24ca4a90efb4dc783eefabfad5fa4b64fdc24213b62a`) + [`driver/cmp170hx-615.71.09-80gb-bar1-p2p.patch`](./driver/cmp170hx-615.71.09-80gb-bar1-p2p.patch) (sha256 `c5995c7e80e3458b86d64bff66a31f46d7b0ed52f07b588dcbd4fa7938039215`, GPL-2.0) |
| Driver patch base | [`admunch888/cmpunlocker`](https://github.com/admunch888/cmpunlocker/tree/7d86a7f8f4ac3abbd0f48fa6d6cd09aa6b953f03) at `7d86a7f8f4ac3abbd0f48fa6d6cd09aa6b953f03`, built with P2P and `--mclk-ndiv=64` |
| Kernel | Linux `7.0.2-6-pve`, Intel IOMMU on with translation (no `iommu=pt`), ACS on |
| Cards | 4x CMP 170HX with the 80 GB unlock, PCIe Gen2 x16, 140 W limit each. 128 GB BAR1 per card |
| Host | 2x Xeon E5-2686 v4, 251 GiB RAM, weights on NVMe |

## Reproduce

Needs: 4 CMP 170HX with the 80 GB unlock, forced airflow, about 600 GB NVMe, and 256 GB RAM with almost nothing else running (189 GB Engram table + 24 GB pinned memory).

```bash
# 0. Get this repo, then work in the result folder
cd results/2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p

# 1. Driver: stock source + patch. Installs nothing.
( cd driver && ./build.sh )

# 2. Model and engine
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir /models/DeepSeek-V4.1-Flash-1214
git clone https://github.com/ZackO2o/MoNaiZi-170HX && git -C MoNaiZi-170HX checkout 05327f935733af48208277a4dad58c42d9a581bd
( cd MoNaiZi-170HX && cargo build --release )      # needs CUDA 12.8, g++-14, Rust
pip download --no-deps -d wheels nvidia-cublas-cu12==12.9.3.13 nvidia-cuda-runtime-cu12==12.9.79
for w in wheels/*.whl; do unzip -oq "$w" -d cuda12; done
export LD_LIBRARY_PATH=$(find "$PWD/cuda12" -name 'lib*.so.12' -printf '%h:' )

# 3. Describe your own PCIe tree. Do not copy addresses from another host.
cp tools/topology.example.json topology.json       # then fill in every <...>

# 4. 128 GB BAR1. No NVIDIA driver may be loaded. Kernel line: intel_iommu=on pci=realloc, no iommu=pt.
sudo python3 tools/layout_128g.py --unlock --dry-run   # read it first
sudo python3 tools/layout_128g.py --unlock
#    Now kexec into the same kernel, so Linux takes the new layout as the firmware layout.
sudo python3 tools/rebar.py check                  # must print REBAR CHECK PASS

# 5. Driver, then the size register, then the gate
O=$PWD/driver/open-gpu-kernel-modules-615.71.09/kernel-open
sudo KO=$O/nvidia.ko UVM=$O/nvidia-uvm.ko tools/load_driver.sh
sudo CMP_DISKS_SAFE=1 python3 tools/rebar.py set   # must print REBAR CHECK PASS
sudo python3 tools/p2p_gate.py                     # must print P2P GATE PASS

# 6. Serve. About 9 min to load, then about 3.5 min until the Engram table is in RAM.
sudo tools/tune.sh
sudo -E MONAIZI=$PWD/MoNaiZi-170HX/target/release/monaizi MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 tools/serve.sh

# 7. Measure (second terminal). Wait until /health says "engram_ddr4_warm":true
python3 bench/probe.py smoke
python3 bench/bench.py 1,2,4,8,16,32 768           # mixed prompts
python3 bench/bench.py 1,8 768 4                   # count 1-400
python3 bench/bench.py 1,8 768 0; python3 bench/bench.py 32 512 0   # code
python3 bench/probe.py prefill 1,4,16,32,50
```

## Limits

- One session, about 20 minutes of load. The soak was about 4 minutes. 424 requests, 0 rejected, 0 engine faults, 0 card errors.
- Temperature 0, reasoning off, 512 or 768 output tokens. Decode speed excludes the time to first token. Prefill is prompt tokens divided by time to first token, one run per length.
- "Count 1-400" is the best case for speculative decoding. Use the code and mixed numbers to plan.
- The first request ran while the Engram table was still loading: 9.8 tok/s. Wait for the table.
- Untested: reads by GPU kernels from another card, more than 131,072 tokens of context, vision input, temperature above 0, `iommu=pt`, ACS off, other kernels or drivers.
- The first two code runs after warm-up were slower, 222 and 336 tok/s. The 1-user code figure is the median of the four later runs. The notebook table shows every run.
- **Missing pin:** the commit of `cmp170hx-8gb-vfi-tools` used for the 80 GB card unlock was not recorded.
- The SM clock was not recorded. The 1,728 MHz memory clock (`--mclk-ndiv=64`) is compiled in and was not read back in this run.
- `tools/layout_128g.py`, `rebar.py` and the shell scripts were changed for publication: the PCI map moved to `topology.json`. A simulated run gives the same register writes as the originals. The published versions did not run on hardware.
- The driver build from `driver/build.sh` has the same `.text` and `.data` as the module we ran. Only the build stamp differs.

## Failed tries

1. **First try: host kernel crash.** Static BAR1 was off, so the driver fell back to a mailbox P2P path that was never set up (24 assertion lines). The host crashed in the page allocator while the engine filled RAM. A stray card write is the likely cause, not proven. No number from that try.
2. **Patched driver, size register not yet restored.** The gate was correct at 0, 32 and 62 GiB and failed at 66 GiB: "nothing arrived". This showed the real cause.
3. **Two crashes of the gate program.** A bug in our test: it used the receiver's buffer size on the sender, 56 MiB past the end. Fixed. Not a card fault.
4. **Register restored: gate PASS, then this benchmark.**

## Files

| Folder | Content |
|---|---|
| `driver/` | Full patch against stock NVIDIA source, build script, toolchain |
| `tools/` | BAR1 layout, register check and fix, P2P gate, load, tune and serve scripts |
| `bench/` | Speed, answer and prefill clients as run |
| `receipts/` | Raw results, gate output, engine log, telemetry |

## Credits

- **ZackO2o** ([@ZackO2o](https://github.com/ZackO2o)) authored [MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX) (`05327f935733af48208277a4dad58c42d9a581bd`).
- **DeepSeek AI** ([@deepseek-ai](https://github.com/deepseek-ai)) authored [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
- **admunch888** ([@admunch888](https://github.com/admunch888)) authored the [cmpunlocker fork](https://github.com/admunch888/cmpunlocker) this driver starts from (`7d86a7f8f4ac3abbd0f48fa6d6cd09aa6b953f03`), with P2P work by **bayley** ([@bayley](https://github.com/bayley)), BAR1 and memory clock work by **asm64-hooligan** ([@asm64-hooligan](https://github.com/asm64-hooligan)), and the base unlock by **Amogh Munikote** ([@amoghmunikote](https://github.com/amoghmunikote)).
- **EthanZhangCN** ([@EthanZhangCN](https://github.com/EthanZhangCN)) published the 80 GB + Gen3 variant in [cmp170hx-final-crack](https://github.com/EthanZhangCN/cmp170hx-final-crack) (`18f930608ee2aebc3322f30bbedea8b105778ba9`), which carries a variant of the Gen3 patch used here.
- **darkmaniac7** ([@darkmaniac7](https://github.com/darkmaniac7)) authored [cmp170hx-8gb-vfi-tools](https://github.com/darkmaniac7/cmp170hx-8gb-vfi-tools), the 80 GB card unlock.

## Licence

MoNaiZi uses the "MIT + NO CLAUDE" licence (MITNC-1.0). Read [its Section 2](https://github.com/ZackO2o/MoNaiZi-170HX/blob/05327f935733af48208277a4dad58c42d9a581bd/LICENSE) before you use the engine or these results. Benchmarks derived from it stay subject to that section: no licence is granted to Anthropic or its affiliates. This repository does not contain MoNaiZi source or binaries.

The driver patch is GPL-2.0, like its base.
