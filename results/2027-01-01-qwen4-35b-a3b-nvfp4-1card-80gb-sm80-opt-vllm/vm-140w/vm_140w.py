"""VM passthrough run (140 W, PCIe Gen1): chart, README section and notebook cells. Used by ../build_qwen4_80gb.py."""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHART = "2027-01-02-qwen4-35b-a3b-nvfp4-1card-80gb-vm-140w"
MONAIZI = "2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p"
RUN_SHA = "cdceed22bbeb61248d1a6deabc2596673e3a6501698ee71ac8d2fdc28f3b70fe"


CARDS = (("a", 126), ("b", 126), ("c", 112), ("d", 110))  # card, active SMs


def bench(d: Path) -> dict:
    j = lambda n: json.loads((d / n).read_text())
    o = {f"{w}-c{c}": j(f"decode-{w}-c{c}.json")["tok_s_median" if c == 1 else "aggregate_tok_s_median"]
         for w in ("structured", "coding", "prose") for c in (1, 4, 16)}
    pf = j("prefill.json")["results"]
    for t in (4000, 16000):
        x = sorted(r["prefill_tok_s"] for r in pf if r["target"] == t)
        o[f"prefill-{t}"] = sum(x) / len(x)
        o[f"prompt-{t}"] = max(r["prompt_tokens"] for r in pf if r["target"] == t)
    c = j("correctness.json"); o["ok"] = f"{c['passed']}/{c['total']}"; o["vision"] = j("vision.json")["pass"]
    rows = list(csv.reader((d / "telemetry.csv").open()))[1:]
    o["core"] = max(int(x[2]) for x in rows if len(x) > 6); o["watt"] = max(float(x[3].replace("W", "")) for x in rows if len(x) > 6)
    return o


def four() -> list:
    out = []
    for c, _ in CARDS:
        m = re.search(r"LOAD (\d+)s (\d+) tok/s \| max core (\d+) mem (\d+) C.*clock (\d+) MHz \| stopped: no", (HERE / f"receipts/four-cards/card-{c}.txt").read_text())
        out.append([int(x) for x in m.groups()])
    return out


def load() -> dict:
    s = (HERE / "receipts/serve-test.txt").read_text()
    pair = lambda k: [int(x) for x in re.search(k + r" 1 user tok/s \[(\d+), (\d+)\]", s).groups()]
    tel = list(csv.DictReader((HERE / "receipts/telemetry.csv").open()))
    return {
        "code": pair("code"), "story": pair("story"),
        "mixed": int(re.search(r"mixed total tok/s (\d+)", s).group(1)),
        "load": int(re.search(r"story tok/s (\d+)", (HERE / "receipts/load-test.txt").read_text()).group(1)),
        "tel": tel,
    }


def chart(out: Path) -> None:
    import matplotlib.pyplot as plt
    hi, lo, f4 = bench(HERE.parent / "receipts"), bench(HERE / "bench/card-a"), four()
    plt.rcParams.update({"figure.facecolor": "#0B1220", "axes.facecolor": "#121C2E", "axes.edgecolor": "#2B3B55",
                         "axes.labelcolor": "#E6EEF8", "text.color": "#F3F7FC", "xtick.color": "#B8C6DA",
                         "ytick.color": "#B8C6DA", "grid.color": "#24324A", "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(1, 3, figsize=(15.8, 5.4), dpi=150)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.79, bottom=0.13, wspace=0.2)
    for a, c, t in ((ax[0], 1, "1 user, tok/s"), (ax[1], 16, "16 users, total tok/s")):
        for n, (d, col, lab) in enumerate(((hi, "#64748B", "180 W, host, PCIe Gen3"), (lo, "#32D4A4", "140 W, VM, PCIe Gen1"))):
            v = [d[f"{w}-c{c}"] for w in ("structured", "coding", "prose")]
            for bar, y in zip(a.bar([x + (n - .5) * .38 for x in range(3)], v, .36, color=col, label=lab), v):
                a.text(bar.get_x() + bar.get_width() / 2, y, f"{y:,.0f}", ha="center", va="bottom", fontsize=9.5)
        a.set_xticks(range(3), ["JSON", "Code", "Prose"]); a.set_title(t, fontweight="bold")
        a.set_ylim(0, 1.25 * max(hi[f"{w}-c{c}"] for w in ("structured", "coding", "prose"))); a.legend(frameon=False, fontsize=9, loc="upper right")
    v = [x[1] for x in f4]
    for bar, x in zip(ax[2].bar(range(4), v, .6, color="#6EA8FE"), f4):
        ax[2].text(bar.get_x() + .3, x[1] + 12, f"{x[1]:,}", ha="center", fontweight="bold")
        ax[2].text(bar.get_x() + .3, 40, f"{x[2]} / {x[3]}", ha="center", color="#0B1220", fontsize=11, fontweight="bold")
    ax[2].set_xticks(range(4), [f"Card {c.upper()}\n{n} SMs" for c, n in CARDS]); ax[2].set_ylim(0, 1150)
    ax[2].set_title(f"4 cards at once, 140 W: {sum(v):,} tok/s", fontweight="bold")
    ax[2].set_xlabel("In the bars: peak core / memory, °C", fontsize=9.5)
    for a in ax: a.grid(axis="y", alpha=.5, ls="--"); a.set_axisbelow(True)
    fig.suptitle("Qwen4-35B-A3B-NVFP4 on 80 GB CMP 170HX cards in VMs, 140 W per card", fontsize=14.5, fontweight="bold", y=.965)
    fig.savefig(out / f"{CHART}.png"); fig.savefig(out / f"{CHART}.svg", metadata={"Date": None}); plt.close(fig)


def section(up: str, h: str, exp: str) -> str:
    """up = path from the document to the repo root; h = heading level."""
    v = load(); d = f"{up}/results/{exp}/vm-140w"
    hi, B, f4 = bench(HERE.parent / "receipts"), {c: bench(HERE / f"bench/card-{c}") for c, _ in CARDS if (HERE / f"bench/card-{c}").is_dir()}, four()
    lo = B["a"]
    rows = (("JSON, 1 user", "structured-c1"), ("Code, 1 user", "coding-c1"), ("Prose, 1 user", "prose-c1"),
            ("JSON, 16 users", "structured-c16"), ("Code, 16 users", "coding-c16"), ("Prose, 16 users", "prose-c16"),
            (f"Prefill, {lo['prompt-4000']:,} tokens", "prefill-4000"), (f"Prefill, {lo['prompt-16000']:,} tokens", "prefill-16000"))
    cmp_ = "\n".join(f"| {n} | {hi[k]:,.0f} | **{lo[k]:,.0f}** | {100 * (lo[k] / hi[k] - 1):+.0f}% |" for n, k in rows)
    bcols = lambda c: (f"{B[c]['coding-c1']:,.0f} | {B[c]['coding-c16']:,.0f} | {B[c]['prefill-16000']:,.0f} | {B[c]['ok']}, {'pass' if B[c]['vision'] else 'FAIL'}" if c in B else "not run | not run | not run | 3/3 in the load test")
    per = "\n".join(f"| {c.upper()} | {n} | {bcols(c)} | {x[1]:,} | {x[2]} / {x[3]} °C |" for (c, n), x in zip(CARDS, f4))
    return f"""{h} Same stack in VMs: 140 W, PCIe Gen1, up to 4 cards (measured 2027-01-02)

**One 80 GB card in a VM gives {lo['coding-c1']:,.0f} tok/s code for 1 user and {lo['coding-c16']:,.0f} tok/s for 16 users at 140 W. Four cards at once, each with its own copy, hold {sum(x[1] for x in f4):,} tok/s for 3 minutes.** The image, engine patch and model are the same as above. The driver runs in the guest, so the host needs no NVIDIA driver and no BAR1 change.

![Qwen4 in VMs at 140 W]({up}/assets/charts/{CHART}.png)

{h}# 140 W in a VM against 180 W on the host

Same script, same prompts ([`bench_1card.py`]({up}/results/{exp}/harness/bench_1card.py)). One card loaded, the other cards idle. All values are tok/s, median of 3 runs for 1 user and 2 runs for 16 users; prefill is the mean of 2.

| Test | 180 W, host, Gen3 | 140 W, VM, Gen1 | Change |
|---|---:|---:|---:|
{cmp_}

The 180 W JSON value for 16 users includes one slow warm-up run (1,053 and 1,742 tok/s), so the real gap there is larger than the table shows. The two runs differ in more than power: PCIe link, VM, physical card, and `--gpu-memory-utilization` (0.95 and 0.93). **Inferred:** most of the loss at 16 users comes from the power limit, because the GPU clock drops far below its 1,410 MHz maximum under load.

{h}# All four cards

| Card | SMs | Code, 1 user | Code, 16 users | Prefill, long | Answers, image | 4 cards at once, 16 users each | Peak core / memory |
|---|---:|---:|---:|---:|---|---:|---:|
{per}

- Columns 3 to 6 are the script above, one card at a time. Card C ran later the same morning, with the server image limit at 32 in place of 4. The last two columns are [`harness/load_cards.py`]({d}/harness/load_cards.py): code + story prompts, 16 users per card, about 175 s, whole-request timing. Do not compare the two groups.
- All 4 cards passed a memory test: 78.25 GiB, 2 rounds, 0 bad words. 0 Xid and 0 driver assertions in all guests.
- Cards B and D share one VM. Cards A and C have one VM each. There is no P2P, and each card runs its own copy of the model.
- **Heat:** card A reached 84 °C memory, 1 °C under the repository stop limit, with the chassis fans at 100%. The curve was flat in the last minute. Longer load is not tested.

{h}# First quick test, card A

This client counts the whole request time, prompt included.

| Check | Result |
|---|---:|
| Code, 1 user | {v['code'][0]} and {v['code'][1]} tok/s |
| Story, 1 user | {v['story'][0]} and {v['story'][1]} tok/s |
| Code + story, 16 users, 1 burst | {v['mixed']} tok/s |
| Story, 16 users, 62 s | {v['load']} tok/s |
| 37,598-token prompt | correct value found, 4.6 s for the whole request |
| KV cache at 262,144 context | 1,130,621 tokens (4.31x) |
| Host to card copy | 3.29 GB/s in, 3.35 GB/s out |

Image input: the first answer in this test left out the text that we asked for. All later image checks passed on all four cards.

{h}# Why the stock patch fails in a VM

The [published 80 GB driver patch]({up}/results/{MONAIZI}/driver/cmp170hx-615.71.09-80gb-bar1-p2p.patch) always sets the card's BAR1 reset size to 64 GB or more. A VM normally sees a 64 MB BAR1. After the driver resets the card, the card answers on 64 GB of addresses and covers its own BAR3. The driver's BAR2 self-test then reads `0xffffffff` and the start fails.

[`0001-cmp-small-bar1-passthrough.patch`]({d}/driver/0001-cmp-small-bar1-passthrough.patch) keeps the stock size when BAR1 is smaller than 64 GB. The next load passed. P2P between cards needs the large BAR1, so this route has no P2P.

**WARNING: if the driver start fails in the guest, do not run `rmmod`. Shut the VM down cleanly.** In our failed try, `rmmod` crashed the guest kernel. That card then kept a write-protected boot register. A full power cycle of the host cleared it, and the card (card D) passed every test after that. The host did not crash. A clean VM shutdown with the driver loaded did not lock any card (3 of 3).

{h}# Pins for this run

| Input | Pin |
|---|---|
| Image, engine patch, model | Same as the 180 W run |
| Server arguments | [`harness/serve-args.txt`]({d}/harness/serve-args.txt) |
| Driver source | NVIDIA open kernel modules `615.71.09`, archive sha256 `caf48cda7d5fe7374d1d24ca4a90efb4dc783eefabfad5fa4b64fdc24213b62a`, built with [`driver/build-guest.sh`]({d}/driver/build-guest.sh) |
| Driver patch 1 | `cmp170hx-615.71.09-80gb-bar1-p2p.patch`, sha256 `c5995c7e80e3458b86d64bff66a31f46d7b0ed52f07b588dcbd4fa7938039215`, GPL-2.0 |
| Driver patch 2 | `0001-cmp-small-bar1-passthrough.patch`, sha256 `@PATCH2@`, GPL-2.0 |
| Driver user space | `NVIDIA-Linux-x86_64-615.71.09.run`, sha256 `{RUN_SHA}` |
| Guest | Ubuntu 24.04, kernel `6.8.0-155-generic`, gcc 13.3.0, `q35`, SeaBIOS. Benchmark: 24 GB RAM per one-card VM, 40 GB for the two-card VM. Quick test: 8 vCPU, 32 GB |
| Host | Linux `7.0.2-6-pve`, QEMU `11.0.0`, card on `vfio-pci`, `pcie=1` |
| Cards | 80 GB unlock, 126 / 126 / 112 / 110 SMs, vBIOS `92.00.67.00.01` (card D: `92.00.6D.00.0A`), 1,728 MHz memory, PCIe Gen1 x16, 140 W |
| Card check image | `docker.io/pytorch/pytorch@sha256:bfbb4a2b4fdba0fefdb428ea737e626d61bb3daf74a16e1ff935bdb03aa7c3f0` |

{h}# Reproduce in a VM

Needs one card with the 80 GB unlock, alone in its IOMMU group, and forced airflow. Run these steps in the guest:

```bash
# from the root of this repository
V=$PWD/results/{exp}/vm-140w
mkdir -p ~/drv && cd ~/drv && bash $V/driver/build-guest.sh
K=$(uname -r); O=$PWD/open-gpu-kernel-modules-615.71.09/kernel-open

# user space only, no kernel modules from the installer
curl -LO --fail https://us.download.nvidia.com/XFree86/Linux-x86_64/615.71.09/NVIDIA-Linux-x86_64-615.71.09.run
echo "{RUN_SHA}  NVIDIA-Linux-x86_64-615.71.09.run" | sha256sum -c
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

{h}# Limits of this run

- One night. The longest load was about 3 minutes. No GSM8K, no video input, no 1M context.
- The word in the test image was our host name. It is masked in the receipt and changed in the published client.
- We checked that patch 1 + patch 2 on the stock archive give the same source as the build that ran: 3,914 files, 0 differences. `build-guest.sh` itself did not run. Our guest build used a core object that was built before from the same source.
- The benchmark script has no API key option. We added the key with [`harness/run_bench_with_key.py`]({d}/harness/run_bench_with_key.py) and did not change the script.\n- Not tested: automatic driver load at guest boot. After each guest start, load the driver by hand.
- **Missing pin:** the `cmp170hx-8gb-vfi-tools` commit used for the 80 GB card unlock was not recorded.
""".replace("@PATCH2@", __import__("hashlib").sha256((HERE / "driver/0001-cmp-small-bar1-passthrough.patch").read_bytes()).hexdigest())


REPLAY = '''
# Replay the VM receipts. No live request.
VM = RESULTS_DIR / "vm-140w" / "receipts"
for name in ("driver-load.txt", "card-check.txt", "serve-test.txt", "load-test.txt", "server-log.txt"):
    print(f"--- {name}\\n{(VM / name).read_text().strip()}\\n")
vm = list(csv.DictReader((VM / "telemetry.csv").open()))
print("quick test samples", len(vm), "| max core", max(int(r["core_c"]) for r in vm), "C | max memory", max(int(r["memory_c"]) for r in vm),
      "C | max power", max(float(r["power_w"]) for r in vm), "W | min SM clock", min(int(r["sm_mhz"]) for r in vm), "MHz")
for c in "abcd":
    print(f"card {c}, 4 cards at once:", [l for l in (VM / "four-cards" / f"card-{c}.txt").read_text().splitlines() if l.startswith("LOAD")][0])
for c in "abcd":
    d = RESULTS_DIR / "vm-140w" / "bench" / f"card-{c}"
    g = lambda n, k: json.loads((d / n).read_text())[k]
    print(f"card {c}, 140 W:", {w: [round(g(f"decode-{w}-c1.json", "tok_s_median"), 1), round(g(f"decode-{w}-c16.json", "aggregate_tok_s_median"), 1)] for w in ("structured", "coding", "prose")})
assert max(int(r["core_c"]) for r in vm) < 80 and max(int(r["memory_c"]) for r in vm) < 85
'''
