#!/usr/bin/env python3
"""Build the chart, the executed notebook and the result card from receipts/. Needs matplotlib, nbformat, nbclient, ipykernel."""
import csv, json, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent.name
RES = REPO / "results" / EXP
CHART = REPO / "assets" / "charts" / EXP
NB = REPO / "notebooks" / f"{EXP}.ipynb"
MODEL = "1589ebaad349c28fa53ee02584ff0b48c1728522"
MZ = "05327f935733af48208277a4dad58c42d9a581bd"
BASE = "7d86a7f8f4ac3abbd0f48fa6d6cd09aa6b953f03"
PATCH = "c5995c7e80e3458b86d64bff66a31f46d7b0ed52f07b588dcbd4fa7938039215"


def rows(name):
    return [json.loads(l) for l in (RES / "receipts" / name).read_text().splitlines() if l.startswith("{")]


def metrics():
    b, s = rows("bench.jsonl"), rows("soak.jsonl")
    dec = [r for r in b if "c" in r]
    warm = dec[1:]  # the first row ran while the Engram table was still loading
    one = lambda p: [r["decode_tok_s_per_user"] for r in warm if r["c"] == 1 and str(r["prompt"]) == p and isinstance(r["prompt"], str)]
    last = lambda p: [r["decode_tok_s_per_user"] for r in warm if r["c"] == 1 and r["prompt"] == p][-1]
    agg = lambda c, p: [r["total_tok_s"] for r in warm + s if r["c"] == c and r["prompt"] == p]
    t = list(csv.DictReader((RES / "receipts/telemetry.csv").open()))
    return dict(
        cold=dec[0]["decode_tok_s_per_user"],
        c1={"Count 1-400": st.median(one("4")), "Code": st.median(one("0")), "Explain": last(1), "JSON": last(2), "Story": last(3)},
        code=one("0"), count=one("4"), mix={c: agg(c, "mix") for c in (2, 4, 8, 16, 32)},
        codeagg={c: agg(c, "0") for c in (8, 32)}, count8=agg(8, "4")[0],
        pre=[r for r in b if "prefill_tokens" in r],
        core=max(int(r["core_c"]) for r in t), mem=max(int(r["mem_c"]) for r in t),
        watts=st.mean(float(r["power_w"]) for r in t if int(r["util_pct"]) >= 90 and r["time"] > "22:59:51"))


def chart(m):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    f, a = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)
    f.suptitle("DeepSeek-V4.1-Flash-1214 on 4x CMP 170HX 80 GB, MoNaiZi 1.1.2, P2P on, 140 W per card", fontsize=14, fontweight="bold", x=0.01, ha="left")
    k = list(m["c1"]); v = [m["c1"][x] for x in k]
    bars = a[0].barh(k[::-1], v[::-1], color="#2563eb"); a[0].bar_label(bars, fmt="%.0f", padding=4, fontweight="bold")
    a[0].set_title("One user: depends on the text", loc="left"); a[0].set_xlabel("Decode, tok/s"); a[0].set_xlim(0, 460)
    xs = [2, 4, 8, 16, 32]; mid = [st.median(m["mix"][c]) for c in xs]
    a[1].plot(xs, mid, "o-", color="#2563eb", lw=2, label="Mixed prompts (median)")
    for c, y in zip(xs, mid): a[1].annotate(f"{y:.0f}", (c, y), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=9)
    cy = [st.median(m["codeagg"][c]) for c in (8, 32)]
    a[1].plot([8, 32], cy, "s-", color="#ea580c", lw=2, label="Code only (median)")
    for c, y in zip((8, 32), cy): a[1].annotate(f"{y:,.0f}", (c, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    a[1].set_xscale("log", base=2); a[1].set_xticks(xs, xs); a[1].minorticks_off(); a[1].set_ylim(0, 1600); a[1].legend(frameon=False, loc="upper left")
    a[1].set_title("All users together", loc="left"); a[1].set_xlabel("Users at the same time"); a[1].set_ylabel("Total output, tok/s")
    p = m["pre"][:5]; x = [r["prefill_tokens"] / 1000 for r in p]; y = [r["tok_s"] for r in p]
    a[2].plot(x, y, "o-", color="#059669", lw=2)
    for i, j in zip(x, y): a[2].annotate(f"{j:,}", (i, j), xytext=(8, -13), textcoords="offset points", fontsize=9)
    a[2].set_title("Reading a new prompt, one run each", loc="left"); a[2].set_xlabel("Prompt length, thousand tokens"); a[2].set_ylabel("Prompt tokens / time to first token"); a[2].set_ylim(0, 7500); a[2].set_xlim(-2, 98)
    for q in a: q.grid(alpha=.25)
    f.tight_layout(rect=(0, 0, 1, .95)); f.savefig(f"{CHART}.png"); f.savefig(f"{CHART}.svg"); plt.close(f)
    v = Path(f"{CHART}.svg"); v.write_text("\n".join(l.rstrip() for l in v.read_text().splitlines()) + "\n")


def blocks(m):
    """Markdown shared by the notebook and the result card. `up` is the path to the repo root."""
    rng = lambda v: f"{min(v):,.0f}–{max(v):,.0f}" if max(v) - min(v) >= 1 else f"{v[0]:,.0f}"
    pins = f"""| Input | Pin |
|---|---|
| Engine | [`ZackO2o/MoNaiZi-170HX`](https://github.com/ZackO2o/MoNaiZi-170HX/tree/{MZ}) at `{MZ}` (v1.1.2), licence MITNC-1.0. Binary compiled from this commit: rustc 1.101.0, g++ 14.2.0, CUDA 12.8 (V12.8.93) |
| CUDA libraries at run time | PyPI wheels `nvidia-cublas-cu12==12.9.3.13`, `nvidia-cuda-runtime-cu12==12.9.79` |
| Model | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/{MODEL}) at `{MODEL}`, MIT, original weights, 48 shards |
| Driver | NVIDIA open kernel modules `615.71.09` (source archive sha256 `caf48cda7d5fe7374d1d24ca4a90efb4dc783eefabfad5fa4b64fdc24213b62a`) + [`driver/cmp170hx-615.71.09-80gb-bar1-p2p.patch`](DRV/driver/cmp170hx-615.71.09-80gb-bar1-p2p.patch) (sha256 `{PATCH}`, GPL-2.0) |
| Driver patch base | [`admunch888/cmpunlocker`](https://github.com/admunch888/cmpunlocker/tree/{BASE}) at `{BASE}`, built with P2P and `--mclk-ndiv=64` |
| Kernel | Linux `7.0.2-6-pve`, Intel IOMMU on with translation (no `iommu=pt`), ACS on |
| Cards | 4x CMP 170HX with the 80 GB unlock, PCIe Gen2 x16, 140 W limit each. 128 GB BAR1 per card |
| Host | 2x Xeon E5-2686 v4, 251 GiB RAM, weights on NVMe |"""
    fix = """**The problem.** P2P copies were correct up to 62 GiB and lost above 64 GiB, with no error in the log.

**The cause (measured).** Every driver load resets the card. The reset puts the BAR1 size register (PCI config `0xbc0`) back from 128 GB to 64 GB. Linux and the PCIe bridges still use 128 GB. An address above 64 GiB then reaches no card.

**The fix (measured).** After the driver load, write size 17 (128 GB) back to `0xbc0` on each card (`tools/rebar.py set`). Memory decode is off for about 20 µs during the write. Repeat it after every driver load or card reset.

**The driver patch.** It uses the PCI size for BAR1, so static BAR1 turns on without `RMForceStaticBar1`. It refuses the old mailbox path when no mailbox exists, and it reports P2P as unsupported in that case.

**The proof.** `tools/p2p_gate.py` passed: 12 directions, 1 and 64 MiB blocks, at 0, 32, 62 and 66 GiB and at the end of the buffer. Every byte matched, and a 64 GiB pattern in host memory did not change. Do not use `nvidia-smi topo -p2p` as proof: this patch set forces its answer."""
    warn = """> **WARNING: data loss.** A wrong P2P address can write into host memory. Our first try, before this fix, crashed the host kernel while the model loaded. Run the steps with no writable file system mounted (we used a system that runs only from RAM) until the gate passes. Back up first. You do this at your own risk."""
    steps = f"""```bash
# 0. Get this repo, then work in the result folder
cd results/{EXP}

# 1. Driver: stock source + patch. Installs nothing.
( cd driver && ./build.sh )

# 2. Model and engine
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision {MODEL} --local-dir /models/DeepSeek-V4.1-Flash-1214
git clone https://github.com/ZackO2o/MoNaiZi-170HX && git -C MoNaiZi-170HX checkout {MZ}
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
```"""
    need = "Needs: 4 CMP 170HX with the 80 GB unlock, forced airflow, about 600 GB NVMe, and 256 GB RAM with almost nothing else running (189 GB Engram table + 24 GB pinned memory)."
    limits = f"""- One session, about 20 minutes of load. The soak was about 4 minutes. 424 requests, 0 rejected, 0 engine faults, 0 card errors.
- Temperature 0, reasoning off, 512 or 768 output tokens. Decode speed excludes the time to first token. Prefill is prompt tokens divided by time to first token, one run per length.
- "Count 1-400" is the best case for speculative decoding. Use the code and mixed numbers to plan.
- The first request ran while the Engram table was still loading: {m['cold']:.1f} tok/s. Wait for the table.
- Untested: reads by GPU kernels from another card, more than 131,072 tokens of context, vision input, temperature above 0, `iommu=pt`, ACS off, other kernels or drivers.
- The first two code runs after warm-up were slower, 222 and 336 tok/s. The 1-user code figure is the median of the four later runs. The notebook table shows every run.
- **Missing pin:** the commit of `cmp170hx-8gb-vfi-tools` used for the 80 GB card unlock was not recorded.
- The SM clock was not recorded. The 1,728 MHz memory clock (`--mclk-ndiv=64`) is compiled in and was not read back in this run.
- `tools/layout_128g.py`, `rebar.py` and the shell scripts were changed for publication: the PCI map moved to `topology.json`. A simulated run gives the same register writes as the originals. The published versions did not run on hardware.
- The driver build from `driver/build.sh` has the same `.text` and `.data` as the module we ran. Only the build stamp differs."""
    cmp_ = f"""| | This run | MoNaiZi README (community-reported) | Our vLLM run, 2026-12-31 |
|---|---:|---:|---:|
| Setup | 140 W, Gen2, P2P | 250 W TDP cards, Gen4, P2P | 180 W, Gen3, no P2P |
| 1 user, structured | {m['c1']['Count 1-400']:.0f} | 424 | 311 |
| 1 user, code | {m['c1']['Code']:.0f} | 273 | 226 |
| 8 users, code | {rng(m['codeagg'][8])} | 744 | 381 |
| 32 users | {rng(m['codeagg'][32])} (code) | 1,375 | not run |
| Prefill, about 64K | {m['pre'][4]['tok_s']:,} (83K) | 19,093 | not run |

Different prompts, power and links, so this is orientation and not a controlled comparison. Prefill is about 3x below the MoNaiZi README. The likely reason is the slower PCIe link and the lower power (inferred, not tested)."""
    hist = """1. **First try: host kernel crash.** Static BAR1 was off, so the driver fell back to a mailbox P2P path that was never set up (24 assertion lines). The host crashed in the page allocator while the engine filled RAM. A stray card write is the likely cause, not proven. No number from that try.
2. **Patched driver, size register not yet restored.** The gate was correct at 0, 32 and 62 GiB and failed at 66 GiB: "nothing arrived". This showed the real cause.
3. **Two crashes of the gate program.** A bug in our test: it used the receiver's buffer size on the sender, 56 MiB past the end. Fixed. Not a card fault.
4. **Register restored: gate PASS, then this benchmark.**"""
    lic = """MoNaiZi uses the "MIT + NO CLAUDE" licence (MITNC-1.0). Read [its Section 2](https://github.com/ZackO2o/MoNaiZi-170HX/blob/""" + MZ + """/LICENSE) before you use the engine or these results. Benchmarks derived from it stay subject to that section: no licence is granted to Anthropic or its affiliates. This repository does not contain MoNaiZi source or binaries."""
    cred = f"""- **ZackO2o** ([@ZackO2o](https://github.com/ZackO2o)) authored [MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX) (`{MZ}`).
- **DeepSeek AI** ([@deepseek-ai](https://github.com/deepseek-ai)) authored [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
- **admunch888** ([@admunch888](https://github.com/admunch888)) authored the [cmpunlocker fork](https://github.com/admunch888/cmpunlocker) this driver starts from (`{BASE}`), with P2P work by **bayley** ([@bayley](https://github.com/bayley)), BAR1 and memory clock work by **asm64-hooligan** ([@asm64-hooligan](https://github.com/asm64-hooligan)), and the base unlock by **Amogh Munikote** ([@amoghmunikote](https://github.com/amoghmunikote)).
- **EthanZhangCN** ([@EthanZhangCN](https://github.com/EthanZhangCN)) published the 80 GB + Gen3 variant in [cmp170hx-final-crack](https://github.com/EthanZhangCN/cmp170hx-final-crack) (`18f930608ee2aebc3322f30bbedea8b105778ba9`), which carries a variant of the Gen3 patch used here.
- **darkmaniac7** ([@darkmaniac7](https://github.com/darkmaniac7)) authored [cmp170hx-8gb-vfi-tools](https://github.com/darkmaniac7/cmp170hx-8gb-vfi-tools), the 80 GB card unlock."""
    hero = f"""| Metric | Measured |
|---|---|
| Decode, 1 user | **{m['c1']['Count 1-400']:.0f} tok/s** counting, **{m['c1']['Code']:.0f} tok/s** code, {m['c1']['Story']:.0f} tok/s story |
| Best total | **{max(m['codeagg'][32]):,.0f} tok/s**, 32 users, code ({rng(m['mix'][32])} with mixed prompts) |
| Prefill | {m['pre'][4]['tok_s']:,} tok/s at 83K tokens, {m['pre'][1]['tok_s']:,}–{m['pre'][5]['tok_s']:,} at 6.7K |
| Time to first token | {m['pre'][5]['ttft_s']}–{m['pre'][1]['ttft_s']} s at 6.7K tokens, {m['pre'][4]['ttft_s']} s at 83K |"""
    return dict(pins=pins, fix=fix, warn=warn, steps=steps, need=need, limits=limits, cmp=cmp_, hist=hist, lic=lic, cred=cred, hero=hero, rng=rng)


def notebook(m, b):
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    R = f"../results/{EXP}"
    pins = b["pins"].replace("DRV", R)
    cells = [
        md(f"# DeepSeek-V4.1-Flash-1214 on 4x CMP 170HX 80 GB with working P2P (MoNaiZi)\n\n{b['hero']}\n\n![Decode, total output and prefill](../assets/charts/{EXP}.png)\n\n```bash\nhf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision {MODEL}\n```\n\nPatch, tools and receipts: [`results/{EXP}/`]({R}/README.md)"),
        code(f'import csv, json, os, statistics as st\nfrom pathlib import Path\nfrom IPython.display import Markdown, display\n\nLIVE = False  # True sends the last request to MONAIZI_URL\nR = Path("{R}/receipts")\nprint("LIVE =", LIVE, "| receipts:", len(list(R.iterdir())))'),
        md(f"## 1. TL;DR\n\n**Measured:** card-to-card copies work over the full 80 GB, and the original DeepSeek weights run on four cards at 140 W each. The missing step was one register that every driver load resets.\n\n| Check | Result |\n|---|---|\n| P2P gate | PASS, 12 directions, all bytes correct |\n| Answers | 5/5 before, between and after the load runs |\n| Load time | 524 s, then 209 s for the Engram table |\n| Temperature | max {m['core']} °C core, {m['mem']} °C memory |\n| Power | {m['watts']:.0f} W per card on average while busy, 140 W limit |\n| Errors | 0 rejected requests, 0 engine faults, 0 card errors |\n\n### Pins\n\n{pins}"),
        md("## 2. Visible results\n\nEvery table below is computed from the committed receipts."),
        code('''def table(head, rows):
    display(Markdown("\\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])))
def load(n): return [json.loads(l) for l in (R / n).read_text().splitlines() if l.startswith("{")]
names = {"0": "code", "1": "explain", "2": "JSON", "3": "story", "4": "count 1-400", "mix": "mixed"}
bench, soak = load("bench.jsonl"), load("soak.jsonl")
runs = [("warm-up" if i == 0 else "bench", r) for i, r in enumerate(r for r in bench if "c" in r)] + [("soak", r) for r in soak]
table(["Phase", "Users", "Prompt", "OK", "Output tokens", "Total tok/s", "Decode tok/s per user", "First token, s"],
      [[p, r["c"], names[str(r["prompt"])], f'{r["ok"]}/{r["c"]}', r["tokens"], r["total_tok_s"], r["decode_tok_s_per_user"], r["ttft_s"]] for p, r in runs])'''),
        code('''table(["Prompt tokens", "Cached", "First token, s", "Prefill tok/s", "Hidden number found"],
      [[r["prefill_tokens"], r["cached"], r["ttft_s"], r["tok_s"], "yes" if r["needle"] else "NO"] for r in bench if "prefill_tokens" in r])
print((R / "smoke.txt").read_text())'''),
        md("### P2P above 64 GiB\n\n" + b["fix"]),
        code('print((R / "driver-load.txt").read_text())\nprint((R / "p2p-gate-pass.txt").read_text())'),
        code('''t = list(csv.DictReader((R / "telemetry.csv").open()))
out = []
for g in "0123":
    x = [r for r in t if r["gpu"] == g]; busy = [float(r["power_w"]) for r in x if int(r["util_pct"]) >= 90 and r["time"] > "22:59:51"]
    assert max(int(r["core_c"]) for r in x) < 80 and max(int(r["mem_c"]) for r in x) < 85
    out.append([g, max(int(r["core_c"]) for r in x), max(int(r["mem_c"]) for r in x), round(st.mean(busy)), max(int(r["mem_used_mib"]) for r in x)])
table(["Card", "Max core °C", "Max memory °C", "Mean W while busy", "Max memory used, MiB"], out)
h = json.loads((R / "health-after-soak.json").read_text()); print(h["total_requests"], "requests,", h["rejected_requests"], "rejected,", h["watchdog"]["total"], "engine faults")'''),
        md("### Next to other runs\n\n" + b["cmp"]),
        md(f"## 3. Reproduce\n\n{b['warn']}\n\n{b['need']}\n\n{b['steps']}\n\n### Try your own prompt"),
        code('''import urllib.request
PROMPT = "Write a Python function that merges two sorted lists."
body = {"model": "DeepSeek-V4.1-Flash-1214-170HX", "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 256, "temperature": 0, "reasoning_effort": "off"}
if LIVE:
    req = urllib.request.Request(os.environ["MONAIZI_URL"].rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    a = json.load(urllib.request.urlopen(req, timeout=300)); print(a["choices"][0]["message"]["content"]); print("usage:", a["usage"])
else:
    print("LIVE = False. Request that would be sent:"); print(json.dumps(body, indent=2))'''),
        md(f"## 4. Appendix\n\n<details>\n<summary><strong>Limits, failed tries, licence, credits</strong></summary>\n\n### Limits\n\n{b['limits']}\n\n### Failed tries\n\n{b['hist']}\n\n### Licence\n\n{b['lic']}\n\n### Credits\n\n{b['cred']}\n\n</details>"),
    ]
    nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    for i, c in enumerate(nb.cells): c["id"] = f"cell-{i:02d}"
    NotebookClient(nb, timeout=60, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}}).execute()
    for c in nb.cells: c.get("metadata", {}).pop("execution", None)
    nbformat.write(nb, NB)


def card(m, b):
    r = b["rng"]
    mix = "\n".join(f"| {c} | mixed | {r(m['mix'][c])} |" for c in m["mix"])
    (RES / "README.md").write_text(f"""# DeepSeek-V4.1-Flash-1214 on 4x CMP 170HX 80 GB, MoNaiZi 1.1.2, P2P on

Status: measured
Date: 2027-01-01

{b['hero']}

![Decode, total output and prefill](../../assets/charts/{EXP}.png)

Notebook: [`notebooks/{EXP}.ipynb`](../../notebooks/{EXP}.ipynb)

## P2P above 64 GiB

{b['fix']}

{b['warn']}

## Results

| Users | Prompt | Total tok/s |
|---:|---|---:|
| 1 | count 1-400 | {r(m['count'])} (decode) |
| 1 | code | {r(m['code'])} (decode) |
{mix}
| 8 | code | {r(m['codeagg'][8])} |
| 32 | code | {r(m['codeagg'][32])} |
| 8 | count 1-400 | {m['count8']:,.0f} |

Max {m['core']} °C core and {m['mem']} °C memory. Answers 5/5 three times.

{b['cmp']}

## Pins

{b['pins'].replace('DRV', '.')}

## Reproduce

{b['need']}

{b['steps']}

## Limits

{b['limits']}

## Failed tries

{b['hist']}

## Files

| Folder | Content |
|---|---|
| `driver/` | Full patch against stock NVIDIA source, build script, toolchain |
| `tools/` | BAR1 layout, register check and fix, P2P gate, load, tune and serve scripts |
| `bench/` | Speed, answer and prefill clients as run |
| `receipts/` | Raw results, gate output, engine log, telemetry |

## Credits

{b['cred']}

## Licence

{b['lic']}

The driver patch is GPL-2.0, like its base.
""")


if __name__ == "__main__":
    m = metrics(); b = blocks(m); chart(m); card(m, b); notebook(m, b)
    print(json.dumps({k: v for k, v in m.items() if k != "pre"}, indent=1))
