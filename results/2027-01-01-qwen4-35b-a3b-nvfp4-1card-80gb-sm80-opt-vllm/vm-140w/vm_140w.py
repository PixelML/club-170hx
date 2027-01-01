"""VM passthrough run (140 W, PCIe Gen1): chart, README section and notebook cells. Used by ../build_qwen4_80gb.py."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHART = "2027-01-02-qwen4-35b-a3b-nvfp4-1card-80gb-vm-140w"
MONAIZI = "2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p"
RUN_SHA = "cdceed22bbeb61248d1a6deabc2596673e3a6501698ee71ac8d2fdc28f3b70fe"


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
    v = load()
    plt.rcParams.update({"figure.facecolor": "#0B1220", "axes.facecolor": "#121C2E", "axes.edgecolor": "#2B3B55",
                         "axes.labelcolor": "#E6EEF8", "text.color": "#F3F7FC", "xtick.color": "#B8C6DA",
                         "ytick.color": "#B8C6DA", "grid.color": "#24324A", "font.family": "DejaVu Sans"})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.8, 5.2), dpi=150)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.80, bottom=0.17, wspace=0.22)
    names = ["Story\n1 user", "Code\n1 user", "Story, 62 s\n16 users", "Code + story\n16 users"]
    vals = [sum(v["story"]) / 2, sum(v["code"]) / 2, v["load"], v["mixed"]]
    for bar, y in zip(a.bar(names, vals, 0.6, color=["#6EA8FE", "#6EA8FE", "#32D4A4", "#32D4A4"]), vals):
        a.text(bar.get_x() + bar.get_width() / 2, y + 15, f"{y:,.0f}", ha="center", fontweight="bold")
    a.set_title("Output tok/s, whole request time", fontweight="bold"); a.set_ylim(0, 1050)
    t = [r for r in v["tel"] if r["run"] == "load-test"]; x = [int(r["sample"]) for r in t]
    for k, lab, col in (("memory_c", "Memory", "#F2789F"), ("core_c", "Core", "#F2B84B")):
        y = [int(r[k]) for r in t]; b.plot(x, y, "o-", color=col); b.text(x[-1] + .15, y[-1], f"{lab}\nmax {max(y)}", color=col, va="center")
    b.set_title("Temperature in the 62 s load, °C", fontweight="bold"); b.set_ylim(60, 90); b.set_xlim(.5, 10.8)
    y = [int(r["sm_mhz"]) for r in t]; c.plot(x, y, "o-", color="#32D4A4"); c.set_ylim(0, 1500); c.set_xlim(.5, 10.8)
    c.axhline(1410, color="#64748B", ls="--"); c.text(.7, 1430, "1,410 MHz maximum", color="#B8C6DA", fontsize=9)
    c.text(x[-1] + .15, y[-1], f"{y[-1]} MHz", color="#32D4A4", va="center")
    c.set_title("GPU clock in the 62 s load, MHz", fontweight="bold")
    for ax in (b, c): ax.set_xlabel("Sample, about 8 s apart"); ax.set_xticks(x)
    for ax in (a, b, c): ax.grid(axis="y", alpha=.5, ls="--"); ax.set_axisbelow(True)
    fig.suptitle("Qwen4-35B-A3B-NVFP4 in a VM: one 80 GB CMP 170HX, 140 W, PCIe Gen1 x16", fontsize=14.5, fontweight="bold", y=.965)
    fig.savefig(out / f"{CHART}.png"); fig.savefig(out / f"{CHART}.svg", metadata={"Date": None}); plt.close(fig)


def section(up: str, h: str, exp: str) -> str:
    """up = path from the document to the repo root; h = heading level."""
    v = load(); d = f"{up}/results/{exp}/vm-140w"
    return f"""{h} Same stack in a VM: 140 W, PCIe Gen1 (measured 2027-01-02)

**One 80 GB card passed through to a VM serves Qwen4 at about {sum(v['code'])//2} tok/s for 1 user (code) and {v['mixed']} tok/s for 16 users.** The image, engine patch and model are the same as above. The driver runs in the guest, so the host needs no NVIDIA driver and no BAR1 change.

![Qwen4 in a VM at 140 W]({up}/assets/charts/{CHART}.png)

| Check | Result | Runs |
|---|---:|---|
| Code, 1 user | {v['code'][0]} and {v['code'][1]} tok/s | 2, after 1 warm-up |
| Story, 1 user | {v['story'][0]} and {v['story'][1]} tok/s | 2, after 1 warm-up |
| Code + story, 16 users | {v['mixed']} tok/s total | 1 burst, up to 500 tokens each |
| Story, 16 users, 62 s | {v['load']} tok/s total | 1 |
| 37,598-token prompt | correct value found, 4.6 s for the whole request | 1 |
| KV cache at 262,144 context | 1,130,621 tokens (4.31x), `--gpu-memory-utilization 0.93` | |
| Card memory test | 78.25 GiB, 2 rounds, 0 bad words | |
| Host to card copy | 3.29 GB/s in, 3.35 GB/s out | |
| Highest values | 76 °C core, 84 °C memory, 151.8 W, 75,986 MiB | 18 samples |
| Card errors | 0 Xid, 0 driver assertions | |

**Do not compare these speeds directly with the 180 W table.** This client divides output tokens by the whole request time, prompt included. The 180 W harness does not count the time to first token, and its prompts are different.

- **Measured:** with 16 users the GPU clock fell to 555-675 MHz. The maximum is 1,410 MHz. **Inferred:** the 140 W limit sets the speed here, not the slow PCIe link.
- **Memory reached 84 °C after 62 s and was still close to its peak.** The repository stop limit is 85 °C. Longer full load needs more airflow. Not tested.
- **Image input:** the first answer named both shapes but left out the text that we asked for. A second test read the text correctly. That is 1 image, 2 tests, not a quality score.

{h}# Why the stock patch fails in a VM

The [published 80 GB driver patch]({up}/results/{MONAIZI}/driver/cmp170hx-615.71.09-80gb-bar1-p2p.patch) always sets the card's BAR1 reset size to 64 GB or more. A VM normally sees a 64 MB BAR1. After the driver resets the card, the card answers on 64 GB of addresses and covers its own BAR3. The driver's BAR2 self-test then reads `0xffffffff` and the start fails.

[`0001-cmp-small-bar1-passthrough.patch`]({d}/driver/0001-cmp-small-bar1-passthrough.patch) keeps the stock size when BAR1 is smaller than 64 GB. The next load passed. P2P between cards needs the large BAR1, so this route has no P2P.

**WARNING: if the driver start fails in the guest, do not run `rmmod`. Shut the VM down cleanly.** In our failed try, `rmmod` crashed the guest kernel. That card then kept a write-protected boot register and will probably need a power cycle. The host was not affected.

{h}# Pins for this run

| Input | Pin |
|---|---|
| Image, engine patch, model | Same as the 180 W run |
| Server arguments | [`harness/serve-args.txt`]({d}/harness/serve-args.txt) |
| Driver source | NVIDIA open kernel modules `615.71.09`, archive sha256 `caf48cda7d5fe7374d1d24ca4a90efb4dc783eefabfad5fa4b64fdc24213b62a`, built with [`driver/build-guest.sh`]({d}/driver/build-guest.sh) |
| Driver patch 1 | `cmp170hx-615.71.09-80gb-bar1-p2p.patch`, sha256 `c5995c7e80e3458b86d64bff66a31f46d7b0ed52f07b588dcbd4fa7938039215`, GPL-2.0 |
| Driver patch 2 | `0001-cmp-small-bar1-passthrough.patch`, sha256 `@PATCH2@`, GPL-2.0 |
| Driver user space | `NVIDIA-Linux-x86_64-615.71.09.run`, sha256 `{RUN_SHA}` |
| Guest | Ubuntu 24.04, kernel `6.8.0-155-generic`, gcc 13.3.0, 8 vCPU, 32 GB RAM, `q35`, SeaBIOS |
| Host | Linux `7.0.2-6-pve`, QEMU `11.0.0`, card on `vfio-pci`, `pcie=1` |
| Card | 80 GB unlock, 126 SMs, vBIOS `92.00.67.00.01`, 1,728 MHz memory, PCIe Gen1 x16, 140 W |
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

- One card, one evening, about 3 minutes of load. No GSM8K, no video input, no 1M context.
- The word in the test image was our host name. It is masked in the receipt and changed in the published client.
- We checked that patch 1 + patch 2 on the stock archive give the same source as the build that ran: 3,914 files, 0 differences. `build-guest.sh` itself did not run. Our guest build used a core object that was built before from the same source.
- Not tested: driver load at guest boot, a clean guest restart with this driver, several VMs under load together.
- **Missing pin:** the `cmp170hx-8gb-vfi-tools` commit used for the 80 GB card unlock was not recorded.
""".replace("@PATCH2@", __import__("hashlib").sha256((HERE / "driver/0001-cmp-small-bar1-passthrough.patch").read_bytes()).hexdigest())


REPLAY = '''
# Replay the VM receipts. No live request.
VM = RESULTS_DIR / "vm-140w" / "receipts"
for name in ("driver-load.txt", "card-check.txt", "serve-test.txt", "load-test.txt", "server-log.txt"):
    print(f"--- {name}\\n{(VM / name).read_text().strip()}\\n")
vm = list(csv.DictReader((VM / "telemetry.csv").open()))
print("samples", len(vm), "| max core", max(int(r["core_c"]) for r in vm), "C | max memory", max(int(r["memory_c"]) for r in vm),
      "C | max power", max(float(r["power_w"]) for r in vm), "W | min SM clock", min(int(r["sm_mhz"]) for r in vm), "MHz")
assert max(int(r["core_c"]) for r in vm) < 80 and max(int(r["memory_c"]) for r in vm) < 85
'''
