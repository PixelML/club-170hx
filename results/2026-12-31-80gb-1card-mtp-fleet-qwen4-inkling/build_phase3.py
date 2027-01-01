#!/usr/bin/env python3
"""Build 3 publication charts (PNG+SVG), 3 result READMEs, and 3 executed Jupyter notebooks
for Phase 3: 4x parallel 1-card MTP/DFlash/DSpark models on VFI-unlocked 80 GiB CMP 170HX (sm_80).
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[2]
CHARTS = REPO / "assets" / "charts"
NBS = REPO / "notebooks"
RES = REPO / "results"

EXP_NEMO = "2026-12-31-nemochonk-nano-95b-a7b-1card-80gb-mtp3-llamacpp"
EXP_GLIM = "2026-12-31-muse-glimmer-1.5-30b-1card-80gb-dflash2-llamacpp"
EXP_FLEET = "2026-12-31-80gb-1card-mtp-fleet-qwen4-inkling"

CUDA_DIGEST = "nvidia/cuda@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66"
VLLM_DIGEST = "vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"


def load_arm(exp: str, sp: str, nsp: str) -> dict:
    ds = RES / exp / "receipts" / sp
    dn = RES / exp / "receipts" / nsp
    c1s = {p: json.loads((ds / f"decode-{p}-c1.json").read_text()) for p in ("structured", "coding", "prose")}
    c1n = {p: json.loads((dn / f"decode-{p}-c1.json").read_text()) for p in ("structured", "coding", "prose")}
    c4s = {p: json.loads((ds / f"decode-{p}-c4.json").read_text()) for p in ("structured", "coding", "prose")}
    pf = json.loads((ds / "prefill.json").read_text())["results"]
    pf2 = [x for x in pf if x["target"] == 2000]
    pf8 = [x for x in pf if x["target"] == 8000]
    rows = list(csv.reader((ds / "telemetry.csv").open()))[1:]
    ts = [float(r[2]) for r in rows if len(r) > 6]
    ws = [float(r[3].split()[0]) for r in rows if len(r) > 6]
    vram_mib = max(float(r[5].split()[0]) for r in rows if len(r) > 6)
    corr = json.loads((ds / "correctness.json").read_text())
    vis = json.loads((ds / "vision.json").read_text()) if (ds / "vision.json").exists() else None
    return {
        "c1_nospec": {p: c1n[p]["tok_s_median"] for p in ("structured", "coding", "prose")},
        "c1_spec": {p: c1s[p]["tok_s_median"] for p in ("structured", "coding", "prose")},
        "c1_acc": {p: c1s[p].get("accept_ratio_median") for p in ("structured", "coding", "prose")},
        "c4_agg": {p: c4s[p]["aggregate_tok_s_median"] for p in ("structured", "coding", "prose")},
        "pf_short_toks": int(statistics.median([x["prompt_tokens"] for x in pf2])),
        "pf_short_med": statistics.median([x["prefill_tok_s"] for x in pf2]),
        "pf_short_warm": pf2[-1]["prefill_tok_s"],
        "ttft_short_warm": pf2[-1]["ttft_s"],
        "pf_long_toks": int(statistics.median([x["prompt_tokens"] for x in pf8])),
        "pf_long_med": statistics.median([x["prefill_tok_s"] for x in pf8]),
        "pf_long_warm": pf8[-1]["prefill_tok_s"],
        "ttft_long_warm": pf8[-1]["ttft_s"],
        "vram_gib": vram_mib / 1024.0,
        "max_temp_c": max(ts),
        "med_temp_c": statistics.median(ts),
        "avg_pwr_w": statistics.mean(ws),
        "max_pwr_w": max(ws),
        "corr_pass": corr["passed"],
        "corr_total": corr["total"],
        "vision": vis,
    }


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": "#0B1220",
        "axes.facecolor": "#121C2E",
        "axes.edgecolor": "#2B3B55",
        "axes.labelcolor": "#E6EEF8",
        "text.color": "#F3F7FC",
        "xtick.color": "#B8C6DA",
        "ytick.color": "#B8C6DA",
        "grid.color": "#24324A",
        "font.family": "DejaVu Sans",
    })


def render_single_model_chart(exp: str, title: str, subtitle: str, footer: str, spec_label: str, m: dict):
    setup_style()
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.7), dpi=180)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.17, wspace=0.23)

    C_OFF = "#64748B"
    C_ON = "#32D4A4"
    C_C4 = "#6EA8FE"
    C_PF = "#F2789F"
    C_PFM = "#F2B84B"

    # Panel 1: c=1 spec OFF vs ON
    ax = axes[0]
    cats = ["Structured", "Coding", "Prose"]
    x = [0, 1, 2]
    w = 0.34
    off_v = [m["c1_nospec"][p] for p in ("structured", "coding", "prose")]
    on_v = [m["c1_spec"][p] for p in ("structured", "coding", "prose")]
    b1 = ax.bar([i - w / 2 for i in x], off_v, w, label="Speculation OFF", color=C_OFF)
    b2 = ax.bar([i + w / 2 for i in x], on_v, w, label=spec_label, color=C_ON)
    ax.set_title("c=1 Decode: Spec OFF vs ON", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xticks(x, cats, fontsize=9.5)
    ax.set_ylabel("Median output tok/s")
    ymax = max(max(off_v), max(on_v)) * 1.24
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", alpha=0.55, linestyle="--")
    ax.legend(frameon=False, fontsize=8.8, loc="upper right")
    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + ymax * 0.015, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2, color="#CBD5E1")
    for i, b in enumerate(b2):
        h = b.get_height()
        mult = on_v[i] / max(off_v[i], 1e-6)
        ax.text(b.get_x() + b.get_width() / 2, h + ymax * 0.015, f"{h:.1f}\n({mult:.2f}×)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_ON)

    # Panel 2: c=4 aggregate
    ax = axes[1]
    c4_v = [m["c4_agg"][p] for p in ("structured", "coding", "prose")]
    b4 = ax.bar(x, c4_v, 0.52, color=[C_ON, C_C4, C_PFM])
    ax.set_title(f"c=4 Aggregate Decode ({spec_label})", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xticks(x, cats, fontsize=9.5)
    ax.set_ylabel("Aggregate output tok/s")
    ymax2 = max(c4_v) * 1.22
    ax.set_ylim(0, ymax2)
    ax.grid(axis="y", alpha=0.55, linestyle="--")
    for b in b4:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + ymax2 * 0.018, f"{h:.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    # Panel 3: Prefill (Short & Long: median vs steady rep 1)
    ax = axes[2]
    px = [0, 1]
    plabs = [f"{m['pf_short_toks']:,} tok\n(short)", f"{m['pf_long_toks']:,} tok\n(long)"]
    med_v = [m["pf_short_med"], m["pf_long_med"]]
    warm_v = [m["pf_short_warm"], m["pf_long_warm"]]
    pb1 = ax.bar([i - w / 2 for i in px], med_v, w, label="2-rep median (incl. cold)", color=C_PFM)
    pb2 = ax.bar([i + w / 2 for i in px], warm_v, w, label="Steady uncached (rep 1)", color=C_PF)
    ax.set_title("Novel Prompt Prefill Throughput", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xticks(px, plabs, fontsize=9.2)
    ax.set_ylabel("Input tok/s")
    ymax3 = max(max(med_v), max(warm_v)) * 1.25
    ax.set_ylim(0, ymax3)
    ax.grid(axis="y", alpha=0.55, linestyle="--")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for b in pb1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + ymax3 * 0.015, f"{h:,.0f}", ha="center", va="bottom", fontsize=8.3, color=C_PFM)
    for b in pb2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + ymax3 * 0.015, f"{h:,.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_PF)

    fig.suptitle(title, fontsize=14.2, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885, subtitle, ha="center", fontsize=9.8, color="#A9B4C4")
    fig.text(0.5, 0.025, footer, ha="center", fontsize=8.6, color="#8A9BB5")
    fig.savefig(CHARTS / f"{exp}.png", dpi=180)
    fig.savefig(CHARTS / f"{exp}.svg")
    plt.close(fig)


def render_fleet_chart(all_m: dict):
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.9), dpi=180)
    fig.subplots_adjust(left=0.052, right=0.985, top=0.80, bottom=0.18, wspace=0.22)

    keys = ["nemo", "glim", "qwen4", "ink"]
    labels = ["NemoChonk\n95B MTP3", "Glimmer 1.5\n30B DFlash2", "Qwen4 35B\nAllGPU MTP2", "Inkling 2\nMini DSpark7"]
    x = list(range(4))
    w = 0.25
    C_S, C_C, C_P, C_V = "#32D4A4", "#6EA8FE", "#F2B84B", "#F2789F"

    # Panel 1: c=1 decode with MTP/DFlash/DSpark ON
    ax = axes[0]
    b1 = ax.bar([i - w for i in x], [all_m[k]["c1_spec"]["structured"] for k in keys], w, label="Structured", color=C_S)
    b2 = ax.bar(x, [all_m[k]["c1_spec"]["coding"] for k in keys], w, label="Coding", color=C_C)
    b3 = ax.bar([i + w for i in x], [all_m[k]["c1_spec"]["prose"] for k in keys], w, label="Prose", color=C_P)
    ax.set_title("c=1 Decode (MTP / DFlash-2 / DSpark ON)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("Median output tok/s")
    ax.set_ylim(0, 445)
    ax.grid(axis="y", alpha=0.55, linestyle="--")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 6, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel 2: c=4 aggregate decode
    ax = axes[1]
    g1 = ax.bar([i - w for i in x], [all_m[k]["c4_agg"]["structured"] for k in keys], w, label="Structured", color=C_S)
    g2 = ax.bar(x, [all_m[k]["c4_agg"]["coding"] for k in keys], w, label="Coding", color=C_C)
    g3 = ax.bar([i + w for i in x], [all_m[k]["c4_agg"]["prose"] for k in keys], w, label="Prose", color=C_P)
    ax.set_title("c=4 Aggregate Decode (All 4 Cards Parallel)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("Aggregate output tok/s")
    ax.set_ylim(0, 445)
    ax.grid(axis="y", alpha=0.55, linestyle="--")
    for bars in (g1, g2, g3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 6, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel 3: Steady Long Prefill (10.8K-15.2K tok) + Peak VRAM annotation
    ax = axes[2]
    pf_v = [all_m[k]["pf_long_warm"] for k in keys]
    vram_v = [all_m[k]["vram_gib"] for k in keys]
    pb = ax.bar(x, pf_v, 0.54, color=[C_V, C_S, C_C, C_P])
    ax.set_title("Steady Long Prefill (10.8K–15.2K tok) & VRAM", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("Input tok/s (uncached steady)")
    ax.set_ylim(0, 8800)
    ax.grid(axis="y", alpha=0.55, linestyle="--")
    for i, b in enumerate(pb):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 140, f"{h:,.0f}\n({vram_v[i]:.1f} GiB)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    fig.suptitle("4-Card Parallel Single-GPU MTP Fleet on VFI-Unlocked 80 GiB CMP 170HX (sm_80, 1,728 MHz, 180 W)", fontsize=14.0, fontweight="bold", y=0.95)
    fig.text(0.5, 0.885, "All 4 cards running simultaneously on one host · Max core temps 72–80 °C · 0 NVIDIA Xids · 152.7 GiB host RAM free", ha="center", fontsize=9.8, color="#A9B4C4")
    fig.text(0.5, 0.025, "Measured 2026-12-31. Qwen4-35B-A3B holds full 20B PLE + 35B MoE + mmproj + 131K KV 100% in 80 GiB HBM2e; NemoChonk-Nano-95B fits 1 card (58.8 GiB) only after 80 GiB unlock.", ha="center", fontsize=8.6, color="#8A9BB5")
    fig.savefig(CHARTS / f"{EXP_FLEET}.png", dpi=180)
    fig.savefig(CHARTS / f"{EXP_FLEET}.svg")
    plt.close(fig)


def execute_and_save(nb_path: Path, cells: list):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    nb.cells = cells
    NBS.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(NBS)}})
    client.execute()
    nbformat.write(nb, str(nb_path))
    print(f"Executed & saved {nb_path.name} ({len(cells)} cells)")


def md(s: str):
    return nbformat.v4.new_markdown_cell(s.strip() + "\n")


def code(s: str):
    return nbformat.v4.new_code_cell(s.strip() + "\n")


def build_nemochonk(m: dict):
    exp = EXP_NEMO
    render_single_model_chart(
        exp,
        "Mistral 5 Nano (NemoChonk-95B-A7B) on 1× 80 GiB CMP 170HX (llama.cpp b13876 + 3-tok MTP)",
        "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF (UD-Q4_K_XL + MTP Q8_0 + Pixtral mmproj) · 58.8 GiB / 80 GiB VRAM · 131K ctx · Vision PASS",
        "Measured 2026-12-31 during 4-card parallel run. Fits single CMP 170HX only after 80 GiB VFI unlock. Max temp 78 °C, mean power 80.6 W, 0 Xids.",
        "MTP k=3 (Q8_0)",
        m,
    )

    readme = f"""# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) on 1× 80 GiB CMP 170HX (`llama.cpp b13876` + 3-Token MTP + Vision)

![NemoChonk-Nano-95B 1-card 80 GiB CMP 170HX chart](../../assets/charts/{exp}.png)

Notebook: [`notebooks/{exp}.ipynb`](../../notebooks/{exp}.ipynb)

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
- **Runtime & container:** `ggml-org/llama.cpp` release `b13876` (`llama-b13876-bin-ubuntu-cuda-12.8-x64.tar.gz`) inside `{CUDA_DIGEST}`
- **Hardware & driver:** 1× VFI-unlocked NVIDIA CMP 170HX (`81,920 MiB`, `1,728 MHz` HBM2e, `180 W` cap), NVIDIA Driver `615.71.09`

## Credits

- **Mistral AI** and **NVIDIA (Nemotron Coalition)** authored [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`001e8a39c5a0559a4da5683056bcc5547f0a2a18`).
- **Unsloth AI** ([@unslothai](https://github.com/unslothai)) authored [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`230bd63684ec5070de38c6feecec8ce2767de429`).
- **Georgi Gerganov** ([@ggerganov](https://github.com/ggerganov)) and **ggml-org** ([@ggml-org](https://github.com/ggml-org)) authored [llama.cpp](https://github.com/ggml-org/llama.cpp) `b13876` (MIT).
"""
    (RES / exp / "README.md").write_text(readme, encoding="utf-8")

    cells = [
        md(f"""# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) on 1× 80 GiB CMP 170HX (`llama.cpp b13876` + 3-Token MTP)

| Metric | Measured (`UD-Q4_K_XL` + `mtp-Q8_0` `k=3` + `mmproj-BF16`, `131K` ctx, `180 W` cap) |
|---|---|
| **Decode (`c=1`)** | **`144.3` struct / `101.7` code / `110.4` prose `tok/s`** (`97.9` MTP off → **`1.47×`** struct) |
| **Best Aggregate (`c=4`)** | **`193.1` coding / `190.9` prose / `147.9` structured `tok/s`** (`58.8 GiB / 80 GiB` VRAM) |
| **Prefill (`10,854` tokens)** | **`2,414.5 tok/s`** steady uncached (`1,568.1 tok/s` 2-rep median incl. cold warmup) |
| **TTFT (`10,854` tokens)** | **`4.50 s`** steady uncached (`1.38 s` at `2,736` tokens) |

![NemoChonk-Nano-95B 1-card 80 GiB CMP 170HX chart](../assets/charts/{exp}.png)

```bash
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --revision 230bd63684ec5070de38c6feecec8ce2767de429 --include "UD-Q4_K_XL/*" "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" "mmproj-BF16.gguf"
```

Receipts and harness: [`results/{exp}/`](../results/{exp}/README.md)"""),
        code(f"""# --- Status cell ---
import os
from pathlib import Path

EXPERIMENT = "{exp}"
RESULTS_DIR = Path("../results") / EXPERIMENT
RECEIPTS = RESULTS_DIR / "receipts"
LIVE = False
ENDPOINT_ENV_VAR = "NEMO_URL"
print("LIVE =", LIVE, "| receipts:", sorted(p.name for p in RECEIPTS.iterdir() if p.is_dir()))"""),
        md(f"""## 1. TL;DR

**Verdict (measured):** The `80 GiB` VFI unlock turns a single CMP 170HX into a self-contained **95B-parameter multimodal frontier node**. **`NemoChonk-Nano-95B-A7B-Preview`** (`UD-Q4_K_XL` + 3-token `mtp-Q8_0` + Pixtral `mmproj-BF16` + `131,072` ctx across 4 slots) fits entirely in **`58.8 GiB / 80 GiB` HBM2e** with zero CPU offload, reaching **`144.3 tok/s` `c=1`** (`1.47×` over MTP-off `97.9`), **`193.1 tok/s` `c=4`** aggregate coding, **`2,414.5 tok/s`** steady `10.8K` prefill, and **`PASS`** on real-image vision (`"Left half: red. Right half: blue."`), while running simultaneously alongside three other single-card workloads (`78 °C` max core, `80.6 W` mean, `0` Xids).

### Reproducibility Pins

| Input | Pinned Value |
|---|---|
| **Base model** | `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `001e8a39c5a0559a4da5683056bcc5547f0a2a18` (Mistral 5 Ecosystem Open-Weight License) |
| **GGUF quant + MTP + Vision** | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` @ `230bd63684ec5070de38c6feecec8ce2767de429` (`UD-Q4_K_XL` + `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` + `mmproj-BF16.gguf`) |
| **Runtime & container** | `ggml-org/llama.cpp` `b13876` (`CUDA 12.8`) inside `{CUDA_DIGEST}` |
| **Hardware & driver** | 1× VFI-unlocked CMP 170HX (`81,920 MiB`, `sm_80`, `1,728 MHz` HBM2e, `180 W` cap), NVIDIA Driver `615.71.09` |
| **Preflight confirmation** | Peak `78 °C` core, `58.8 GiB` VRAM, `0` Xids, `152.7 GiB` host RAM free across 4-GPU parallel run. |"""),
        md("## 2. Visible results"),
        code("""import csv, json, statistics
from IPython.display import display, Markdown

def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(headers))) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    display(Markdown("\\n".join(out)))

ds, dn = RECEIPTS / "mtp3", RECEIPTS / "nospec"
rows = []
for p in ("structured", "coding", "prose"):
    jn = json.loads((dn / f"decode-{p}-c1.json").read_text())
    js = json.loads((ds / f"decode-{p}-c1.json").read_text())
    j4 = json.loads((ds / f"decode-{p}-c4.json").read_text())
    rows.append([
        p, f"{jn['tok_s_median']:.1f}", f"{js['tok_s_median']:.1f}",
        f"{js['tok_s_median']/jn['tok_s_median']:.2f}×",
        f"{(js['accept_ratio_median'] or 0)*100:.1f}%",
        f"{j4['aggregate_tok_s_median']:.1f}",
    ])
md_table(["Workload", "c=1 MTP OFF (tok/s)", "c=1 MTP k=3 (tok/s)", "MTP Gain", "Accept Rate", "c=4 agg (tok/s)"], rows)

pf = json.loads((ds / "prefill.json").read_text())["results"]
md_table(["Target", "Measured Prompt Tokens", "Rep", "TTFT (s)", "Prefill (tok/s)"],
         [[r["target"], r["prompt_tokens"], r["rep"], f"{r['ttft_s']:.2f}", f"{r['prefill_tok_s']:.1f}"] for r in pf])

corr = json.loads((ds / "correctness.json").read_text())
vis = json.loads((ds / "vision.json").read_text())
trows = list(csv.reader((ds / "telemetry.csv").open()))[1:]
ts = [float(r[2]) for r in trows if len(r) > 6]
ws = [float(r[3].split()[0]) for r in trows if len(r) > 6]
vram = max(float(r[5].split()[0]) for r in trows if len(r) > 6)
assert max(ts) < 85.0, f"Thermal limit hit: {max(ts)}"
print(f"Correctness (T=0): {corr['passed']}/{corr['total']} | Vision: {'PASS' if vis['pass'] else 'FAIL'} ({vis['content']}) | VRAM peak: {vram/1024:.2f} GiB | Max temp: {max(ts):.0f} °C | Mean power: {statistics.mean(ws):.1f} W")"""),
        md(f"""## 3. Reproduce

```bash
# 1. Pull runtime image and llama.cpp b13876 CUDA 12.8 release
docker pull {CUDA_DIGEST}
curl -fSLO https://github.com/ggml-org/llama.cpp/releases/download/b13876/llama-b13876-bin-ubuntu-cuda-12.8-x64.tar.gz
curl -fSLO https://github.com/ggml-org/llama.cpp/releases/download/b13876/cudart-llama-b13876-bin-ubuntu-cuda-12.8-x64.tar.gz

# 2. Launch 1-card server (UD-Q4_K_XL + MTP Q8_0 k=3 + Pixtral mmproj, 131K ctx)
docker run -d --init --name nemochonk-nano --device nvidia.com/gpu=0 -p 18080:18080 \\
  -v /path/to/llama-b13876:/opt/llama:ro -v /path/to/nemochonk-nano-gguf:/models:ro \\
  -e LD_LIBRARY_PATH=/opt/llama:/opt/llama/cudart-llama-b13876-bin-ubuntu-cuda-12.8-x64 \\
  {CUDA_DIGEST} \\
  /opt/llama/llama-server \\
    -m /models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \\
    --mmproj /models/mmproj-BF16.gguf \\
    --model-draft /models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \\
    --spec-type draft-mtp --spec-draft-n-max 3 -ngld 999 \\
    -t 4 -tb 4 --no-warmup --kv-unified -ngl 999 -fa on --jinja \\
    -c 131072 -np 4 -b 2048 -ub 2048 --alias nemochonk-nano --host 0.0.0.0 --port 18080
```

### Try your own prompt (editable API request)"""),
        code("""import json, urllib.request
PROMPT = "Summarize in two sentences why hybrid linear-attention + sparse-MQA fits 131K context in under 1 GiB of KV cache."
if LIVE:
    base = os.environ[ENDPOINT_ENV_VAR].rstrip("/")
    body = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 256, "temperature": 1.0, "top_p": 1.0, "reasoning_effort": "low"}
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=180).read())
    assert "completion_tokens" in resp.get("usage", {})
    print(resp["choices"][0]["message"]["content"])
    print("usage:", resp["usage"])
else:
    vis = json.loads((RECEIPTS / "mtp3" / "vision.json").read_text())
    print("LIVE = False (replaying committed vision receipt):", json.dumps(vis, indent=2))"""),
        md("""## 4. Appendix

<details>
<summary><strong>Click to expand: Findings, T=0 case-5 reasoning note, and Credits</strong></summary>

1. **Why `80 GiB` unlock matters here:** `UD-Q4_K_XL` (`53.4 GB`) + `mtp-Q8_0` (`3.5 GB`) + `mmproj-BF16` (`3.4 GB`) + KV (`131K` ctx, `-np 4`) consumes `58.8 GiB` VRAM peak — impossible on stock `64 GiB` without offloading layers or dropping vision/MTP.
2. **Correctness `4/5` at `T=0` greedy:** Cases 1–4 (`17*23=391`, `Canberra`, `215`, `Yes`) passed in `20–31` tokens. Case 5 (`ELEPHANT` backwards) entered a `512`-token reasoning loop under greedy `T=0` (`reasoning_chars=1,609`, empty final `content`); Mistral's model card explicitly recommends `temperature=1.0, top_p=1.0, min_p=0.005` instead of greedy `T=0`.
3. **Threadpool contention lesson:** On a 4-core container cpuset, omitting `-t 4 -tb 4` caused `llama-server` to spawn 36 threads and exceed a 300 s load timeout; setting `-t 4 -tb 4 --no-warmup` fixed startup cleanly (`330 s` cold from NVMe).
4. **Credits:** Mistral AI & NVIDIA (Nemotron Coalition) authored `NemoChonk-Nano-95B-A7B-Preview`; Unsloth AI authored the `UD-Q4_K_XL` + `mtp-Q8_0` + `mmproj` GGUFs; Georgi Gerganov & `ggml-org` authored `llama.cpp b13876`.

</details>"""),
    ]
    execute_and_save(NBS / f"{exp}.ipynb", cells)


def build_glimmer(m: dict):
    exp = EXP_GLIM
    render_single_model_chart(
        exp,
        "Muse Glimmer 1.5 30B (QAD INT4 + DFlash-2 k=15 + Vision/Video) on 1× 80 GiB CMP 170HX",
        "meta-models/Muse-Glimmer-1.5-30B-GGUF · llama.cpp b13876 · 21.3 GiB VRAM · 8.37× DFlash-2 speedup · 5/5 correct · Vision PASS",
        "Measured 2026-12-31 during 4-card parallel run. Max core temp 79 °C, mean power 88.2 W, 0 Xids.",
        "DFlash-2 k=15",
        m,
    )

    readme = f"""# Muse Glimmer 1.5 30B (`QAD INT4` + `DFlash-2 k=15` + Vision/Video) on 1× 80 GiB CMP 170HX

![Muse Glimmer 1.5 30B 1-card CMP 170HX chart](../../assets/charts/{exp}.png)

Notebook: [`notebooks/{exp}.ipynb`](../../notebooks/{exp}.ipynb)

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
- **Runtime & container:** `ggml-org/llama.cpp` `b13876` (`CUDA 12.8`) inside `{CUDA_DIGEST}`
- **Hardware & driver:** 1× VFI-unlocked CMP 170HX (`81,920 MiB`, `1,728 MHz` HBM2e, `180 W` cap), NVIDIA Driver `615.71.09`

## Credits

- **Meta (`meta-models`)** authored [Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (`916bf4e6737f6e99751310a7d4c569f21da516aa`), its QAD INT4 weights, and image/video perception encoder.
- **Inco AI** authored the [DFlash-2](https://inco.ai/blog/dflash2/) block-diffusion speculative decoding method.
- **Georgi Gerganov** ([@ggerganov](https://github.com/ggerganov)) and **ggml-org** ([@ggml-org](https://github.com/ggml-org)) authored [llama.cpp](https://github.com/ggml-org/llama.cpp) `b13876` (MIT).
"""
    (RES / exp / "README.md").write_text(readme, encoding="utf-8")

    cells = [
        md(f"""# Muse Glimmer 1.5 30B (`QAD INT4` + `DFlash-2 k=15` + Vision/Video) on 1× 80 GiB CMP 170HX

| Metric | Measured (`INT4-Q4_K` + `DFlash-2 k=15` + `mmproj`, `65K` ctx, `180 W` cap) |
|---|---|
| **Decode (`c=1`)** | **`386.9` struct (`8.37×`) / `217.9` code (`4.81×`) / `93.9` prose (`2.16×`) `tok/s`** |
| **Best Aggregate (`c=4`)** | **`378.6` struct / `289.8` code / `137.9` prose `tok/s`** (`5/5` correct, Vision `PASS`) |
| **Prefill (`10,879` tokens)** | **`1,674.0 tok/s`** (`1,578.4 tok/s` at `2,845` tokens) |
| **TTFT (`10,879` tokens)** | **`6.50 s`** (`1.80 s` at `2,845` tokens) |

![Muse Glimmer 1.5 30B 1-card CMP 170HX chart](../assets/charts/{exp}.png)

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF --revision 916bf4e6737f6e99751310a7d4c569f21da516aa
```

Receipts and harness: [`results/{exp}/`](../results/{exp}/README.md)"""),
        code(f"""# --- Status cell ---
import os
from pathlib import Path

EXPERIMENT = "{exp}"
RESULTS_DIR = Path("../results") / EXPERIMENT
RECEIPTS = RESULTS_DIR / "receipts"
LIVE = False
ENDPOINT_ENV_VAR = "GLIMMER_URL"
print("LIVE =", LIVE, "| receipts:", sorted(p.name for p in RECEIPTS.iterdir() if p.is_dir()))"""),
        md(f"""## 1. TL;DR

**Verdict (measured):** **`Muse-Glimmer-1.5-30B`** (`QAD INT4-Q4_K`) paired with its `1.8 GB` **`DFlash-2` (`k=15`)** block-diffusion drafter delivers an **`8.37×`** single-stream decode uplift on structured JSON (**`46.2 → 386.9 tok/s`**), **`4.81×`** on coding (**`45.3 → 217.9 tok/s`**), and **`2.16×`** on prose (**`43.4 → 93.9 tok/s`**), using only **`21.3 GiB / 80 GiB` VRAM** (leaving `58.7 GiB` for long video/image context or high-batch concurrency), with **`5/5` correctness** and **native Vision `PASS`** (`"Left: red, Right: blue"`).

### Reproducibility Pins

| Input | Pinned Value |
|---|---|
| **GGUF + DFlash-2 + mmproj** | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` |
| **Runtime & container** | `ggml-org/llama.cpp` `b13876` (`CUDA 12.8`) inside `{CUDA_DIGEST}` |
| **Hardware & driver** | 1× VFI-unlocked CMP 170HX (`81,920 MiB`, `sm_80`, `1,728 MHz` HBM2e, `180 W` cap), NVIDIA Driver `615.71.09` |
| **Preflight confirmation** | Peak `79 °C` core, `21.3 GiB` VRAM, `0` Xids, `152.7 GiB` host RAM free across 4-GPU parallel run. |"""),
        md("## 2. Visible results"),
        code("""import csv, json, statistics
from IPython.display import display, Markdown

def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(headers))) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    display(Markdown("\\n".join(out)))

ds, dn = RECEIPTS / "dflash2", RECEIPTS / "nospec"
rows = []
for p in ("structured", "coding", "prose"):
    jn = json.loads((dn / f"decode-{p}-c1.json").read_text())
    js = json.loads((ds / f"decode-{p}-c1.json").read_text())
    j4 = json.loads((ds / f"decode-{p}-c4.json").read_text())
    rows.append([
        p, f"{jn['tok_s_median']:.1f}", f"{js['tok_s_median']:.1f}",
        f"**{js['tok_s_median']/jn['tok_s_median']:.2f}×**",
        f"{(js['accept_ratio_median'] or 0)*100:.1f}%",
        f"{j4['aggregate_tok_s_median']:.1f}",
    ])
md_table(["Workload", "c=1 DFlash OFF", "c=1 DFlash-2 k=15", "Speedup", "Accept Rate", "c=4 agg (tok/s)"], rows)

pf = json.loads((ds / "prefill.json").read_text())["results"]
md_table(["Target", "Measured Prompt Tokens", "Rep", "TTFT (s)", "Prefill (tok/s)"],
         [[r["target"], r["prompt_tokens"], r["rep"], f"{r['ttft_s']:.2f}", f"{r['prefill_tok_s']:.1f}"] for r in pf])

corr = json.loads((ds / "correctness.json").read_text())
vis = json.loads((ds / "vision.json").read_text())
trows = list(csv.reader((ds / "telemetry.csv").open()))[1:]
ts = [float(r[2]) for r in trows if len(r) > 6]
ws = [float(r[3].split()[0]) for r in trows if len(r) > 6]
vram = max(float(r[5].split()[0]) for r in trows if len(r) > 6)
assert max(ts) < 85.0
print(f"Correctness: {corr['passed']}/{corr['total']} | Vision: {'PASS' if vis['pass'] else 'FAIL'} ({vis['content']}) | VRAM peak: {vram/1024:.2f} GiB | Max temp: {max(ts):.0f} °C | Mean power: {statistics.mean(ws):.1f} W")"""),
        md(f"""## 3. Reproduce

```bash
docker pull {CUDA_DIGEST}
docker run -d --init --name muse-glimmer-1.5 --device nvidia.com/gpu=1 -p 18081:18081 \\
  -v /path/to/llama-b13876:/opt/llama:ro -v /path/to/muse-glimmer-1.5-gguf:/models:ro \\
  -e LD_LIBRARY_PATH=/opt/llama:/opt/llama/cudart-llama-b13876-bin-ubuntu-cuda-12.8-x64 \\
  {CUDA_DIGEST} \\
  /opt/llama/llama-server \\
    -m /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \\
    --mmproj /models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 \\
    --model-draft /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \\
    --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \\
    -t 4 -tb 4 --no-warmup --kv-unified -ngl 999 -fa on --jinja \\
    -c 65536 -np 4 -b 2048 -ub 2048 --alias muse-glimmer-1.5 --host 0.0.0.0 --port 18081
```

### Try your own prompt (editable API request)"""),
        code("""import json, urllib.request
PROMPT = "List three advantages of DFlash-2 block drafting over autoregressive MTP on HBM-bandwidth-limited GPUs."
if LIVE:
    base = os.environ[ENDPOINT_ENV_VAR].rstrip("/")
    body = {"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 256, "temperature": 0.0, "reasoning_effort": "low"}
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=180).read())
    assert "completion_tokens" in resp.get("usage", {})
    print(resp["choices"][0]["message"]["content"])
    print("usage:", resp["usage"])
else:
    vis = json.loads((RECEIPTS / "dflash2" / "vision.json").read_text())
    print("LIVE = False (replaying committed vision receipt):", json.dumps(vis, indent=2))"""),
        md("""## 4. Appendix

<details>
<summary><strong>Click to expand: Engineering notes & Credits</strong></summary>

1. **Why DFlash-2 shines on dense 30B:** Without speculation, dense 30B INT4 sits strictly HBM-bandwidth-bound at `43–46 tok/s`. DFlash-2's `1.8 GB` 5-layer parallel block drafter drafts `k=15` tokens in a single pass and verifies them in one batched target forward, hitting `9.8` mean accepted length (`69.3%` accept) on structured JSON (`386.9 tok/s`, **`8.37×`**) and `217.9 tok/s` (`4.81×`) on coding.
2. **Video Intelligence fit:** At `21.3 GiB` total VRAM (including the `1.6 GB` image/video `mmproj`), a single `80 GiB` CMP 170HX can serve large multi-frame video windows (`--image-max-tokens 4096`) or high-concurrency caption batches (`-np 16`) with `58 GiB` of spare KV budget.
3. **Credits:** Meta (`meta-models`) authored `Muse-Glimmer-1.5-30B-GGUF`; Inco AI authored DFlash-2; Georgi Gerganov & `ggml-org` authored `llama.cpp b13876`.

</details>"""),
    ]
    execute_and_save(NBS / f"{exp}.ipynb", cells)


def build_fleet(all_m: dict):
    exp = EXP_FLEET
    q, ink = all_m["qwen4"], all_m["ink"]
    render_fleet_chart(all_m)

    readme = f"""# 4-Card Parallel Single-GPU MTP Fleet on VFI-Unlocked 80 GiB CMP 170HX (`Qwen4-35B-A3B` 100% HBM2e & `Inkling-2-Mini` `DSpark k=7`)

![4-card parallel single-GPU MTP fleet chart](../../assets/charts/{exp}.png)

Notebook: [`notebooks/{exp}.ipynb`](../../notebooks/{exp}.ipynb)

## Summary & Scoreboard

Simultaneous 4-card single-GPU benchmark on **4× VFI-unlocked 80 GiB NVIDIA CMP 170HX (`1,728 MHz` HBM2e, `180 W` cap)** comparing all four Phase 3 models side-by-side and focusing on the **64 GiB → 80 GiB VFI-unlock uplift** for **`Qwen4-35B-A3B`** (`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` + `mmproj` + MTP `k=2`, now **100% GPU HBM2e with zero CPU PLE offload**) and **`Inkling-2-Mini`** (`thinkingmachines/Inkling-2-Mini` on `vLLM SM80` + `DSpark k=7` at `180 W`).

| Model (1× `80 GiB` CMP 170HX, `180 W`) | Spec Method | `c=1` OFF → ON Struct (`tok/s`) | `c=1` OFF → ON Code (`tok/s`) | `c=1` OFF → ON Prose (`tok/s`) | `c=4` agg Struct / Code / Prose (`tok/s`) | Steady Long Prefill (`tok/s`) | Peak VRAM / Temp | Smoke / Vision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **NemoChonk-Nano-95B-A7B** (`llama.cpp b13876`) | `MTP k=3` (`Q8_0`) | `97.9 → 144.3` (`1.47×`) | `97.9 → 101.7` | `97.9 → 110.4` | `147.9 / 193.1 / 190.9` | `2,415` (`10.9K`) | `58.8 GiB` / `78 °C` | `4/5` (`T=0`) · **PASS** |
| **Muse-Glimmer-1.5-30B** (`llama.cpp b13876`) | `DFlash-2 k=15` | `46.2 →` **`386.9`** (`8.37×`) | `45.3 →` **`217.9`** (`4.81×`) | `43.4 → 93.9` (`2.16×`) | **`378.6 / 289.8`** / `137.9` | `1,674` (`10.9K`) | `21.3 GiB` / `79 °C` | **`5/5`** · **PASS** |
| **Qwen4-35B-A3B** (`llama.cpp b13876`, **100% HBM2e**) | `MTP k=2` | `114.0 → 176.2` (`1.55×`, `+49%` vs 64G CPU-PLE) | `77.1 → 76.3` | `73.9 → 72.3` | `194.9 / 162.2 / 129.2` | `4,017` (`15.2K`, `+50%` vs 64G) | `70.6 GiB` / `80 °C` | **`5/5`** · **PASS** |
| **Inkling-2-Mini** (`vLLM SM80` + `sm80-patch`) | `DSpark k=7` | `81.7 →` **`323.1`** (`3.95×`, `+71%` vs 64G) | `81.6 → 142.0` (`1.74×`) | `81.7 →` **`145.9`** (`+55%` vs 64G) | `368.0 / 232.6 /` **`337.2`** | **`7,563`** (`11.4K`) | `28.6 GiB` / `72 °C` | **`5/5`** · text-only |

## Reproducibility Pins

- **`Qwen4-35B-A3B` GGUF:** `unsloth/Qwen4-35B-A3B-GGUF` @ `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` (`UD-Q4_K_XL` + `mmproj-BF16.gguf`) on `llama.cpp b13876` inside `{CUDA_DIGEST}`
- **`Inkling-2-Mini`:** `thinkingmachines/Inkling-2-Mini` @ `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` on `{VLLM_DIGEST}` + `results/2026-11-21-inkling-2-mini-1card-vllm-sm80-dspark-vs-llamacpp/patches/`
- **Hardware & driver:** 4× VFI-unlocked NVIDIA CMP 170HX (`81,920 MiB` × 4, `1,728 MHz` HBM2e, `180 W` cap), NVIDIA Driver `615.71.09`

## Credits

- **Qwen Team** ([@QwenLM](https://github.com/QwenLM)) authored `Qwen4-35B-A3B`; **Unsloth AI** ([@unslothai](https://github.com/unslothai)) authored `unsloth/Qwen4-35B-A3B-GGUF`.
- **Thinking Machines Lab** ([@thinking-machines-lab](https://github.com/thinking-machines-lab)) authored `Inkling-2-Mini` and its DSpark drafter; **vLLM Team** authored `vllm/vllm-openai:inkling-2-mini`.
- **Mistral AI & NVIDIA** authored `NemoChonk-Nano-95B-A7B-Preview`; **Meta (`meta-models`)** authored `Muse-Glimmer-1.5-30B-GGUF`; **Inco AI** authored DFlash-2; **ggml-org** authored `llama.cpp b13876`.
"""
    (RES / exp / "README.md").write_text(readme, encoding="utf-8")

    cells = [
        md(f"""# 80 GiB CMP 170HX 4-Card Parallel MTP Fleet: `Qwen4-35B-A3B` (All-GPU HBM2e) & `Inkling-2-Mini` (`DSpark k=7`)

| Metric | Measured (`180 W` cap, all 4 GPUs running simultaneously, `0` Xids) |
|---|---|
| **Decode (`c=1`)** | `Qwen4` **`176.2`** struct (`1.55×` MTP) · `Inkling-2-Mini` **`323.1`** struct (`3.95×` DSpark) / **`145.9`** prose |
| **Best Aggregate (`c=4`)** | `Qwen4` **`194.9`** struct / `162.2` code · `Inkling-2-Mini` **`368.0`** struct / **`337.2`** prose |
| **Prefill (`11.4K–15.2K` tok)** | `Qwen4` **`4,017 tok/s`** (`15.2K`, `+50%` vs 64G) · `Inkling-2-Mini` **`7,563 tok/s`** (`11.4K` steady) |
| **TTFT (`11.4K–15.2K` tok)** | `Qwen4` **`3.80 s`** (`15.2K`) · `Inkling-2-Mini` **`1.50 s`** (`11.4K` steady) |

![4-card parallel single-GPU MTP fleet chart](../assets/charts/{exp}.png)

```bash
docker pull {VLLM_DIGEST}
```

Receipts and harness: [`results/{exp}/`](../results/{exp}/README.md)"""),
        code(f"""# --- Status cell ---
import os
from pathlib import Path

EXPERIMENT = "{exp}"
RESULTS_DIR = Path("../results") / EXPERIMENT
RECEIPTS = RESULTS_DIR / "receipts"
LIVE = False
ENDPOINT_ENV_VAR = "FLEET_URL"
print("LIVE =", LIVE, "| arms:", sorted(p.name for p in RECEIPTS.iterdir() if p.is_dir()))"""),
        md(f"""## 1. TL;DR

**Verdict (measured):** Running four independent single-card models concurrently across our 4× VFI-unlocked `80 GiB` CMP 170HX cards (`1,728 MHz` HBM2e, `180 W` cap) validates both **new single-card capacity** (`NemoChonk-Nano-95B` at `58.8 GiB` and `Qwen4-35B-A3B` GGUF + 20B PLE **100% on GPU** at `70.6 GiB`) and **VFI clock/SM uplift** over prior `64 GiB / 140 W` runs (`Qwen4` `llama.cpp` structured `+49%` `118.4 → 176.2 tok/s`, prefill `+50%` `2,686 → 4,017 tok/s`; `Inkling-2-Mini` `DSpark k=7` structured `+71%` `189.1 → 323.1 tok/s`, prose `+55%` `94.0 → 145.9 tok/s`), all staying `<= 80 °C` with `0` Xids.

### Reproducibility Pins

| Input | Pinned Value |
|---|---|
| **`Qwen4-35B-A3B`** | `unsloth/Qwen4-35B-A3B-GGUF` @ `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` (`llama.cpp b13876`, `{CUDA_DIGEST}`) |
| **`Inkling-2-Mini`** | `thinkingmachines/Inkling-2-Mini` @ `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` (`{VLLM_DIGEST}` + SM80 patch) |
| **Companion parallel cards** | GPU 0: [`NemoChonk-Nano-95B`](2026-12-31-nemochonk-nano-95b-a7b-1card-80gb-mtp3-llamacpp.ipynb) · GPU 1: [`Muse-Glimmer-1.5-30B`](2026-12-31-muse-glimmer-1.5-30b-1card-80gb-dflash2-llamacpp.ipynb) |
| **Hardware & driver** | 4× VFI-unlocked CMP 170HX (`81,920 MiB` × 4, `1,728 MHz` HBM2e, `180 W` cap), NVIDIA Driver `615.71.09` |
| **Preflight confirmation** | All 4 cards ran simultaneously at `72–80 °C` max core, `0` Xids, `152.7 GiB` host RAM free. |"""),
        md("## 2. Visible results"),
        code("""import csv, json, statistics
from IPython.display import display, Markdown

def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(headers))) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    display(Markdown("\\n".join(out)))

for label, sp, nsp in [("Qwen4-35B-A3B (100% HBM2e, MTP k=2)", "qwen4-mtp2", "qwen4-nospec"), ("Inkling-2-Mini (vLLM SM80, DSpark k=7)", "inkling-dspark7", "inkling-nospec")]:
    ds, dn = RECEIPTS / sp, RECEIPTS / nsp
    display(Markdown(f"### {label}"))
    rows = []
    for p in ("structured", "coding", "prose"):
        jn = json.loads((dn / f"decode-{p}-c1.json").read_text())
        js = json.loads((ds / f"decode-{p}-c1.json").read_text())
        j4 = json.loads((ds / f"decode-{p}-c4.json").read_text())
        acc = f"{js['accept_ratio_median']*100:.1f}%" if js.get("accept_ratio_median") is not None else "—"
        rows.append([p, f"{jn['tok_s_median']:.1f}", f"{js['tok_s_median']:.1f}", f"{js['tok_s_median']/jn['tok_s_median']:.2f}×", acc, f"{j4['aggregate_tok_s_median']:.1f}"])
    md_table(["Workload", "c=1 Spec OFF", "c=1 Spec ON", "Speedup", "Accept", "c=4 agg"], rows)
    pf = json.loads((ds / "prefill.json").read_text())["results"]
    corr = json.loads((ds / "correctness.json").read_text())
    vis = json.loads((ds / "vision.json").read_text()) if (ds / "vision.json").exists() else None
    trows = list(csv.reader((ds / "telemetry.csv").open()))[1:]
    ts = [float(r[2]) for r in trows if len(r) > 6]
    ws = [float(r[3].split()[0]) for r in trows if len(r) > 6]
    vram = max(float(r[5].split()[0]) for r in trows if len(r) > 6)
    assert max(ts) < 85.0
    print(f"Correctness: {corr['passed']}/{corr['total']} | Vision: {vis['pass'] if vis else 'text-only'} | Long prefill steady: {pf[-1]['prefill_tok_s']:.1f} tok/s @ {pf[-1]['prompt_tokens']} tok | VRAM: {vram/1024:.2f} GiB | Max temp: {max(ts):.0f} °C | Mean pwr: {statistics.mean(ws):.1f} W")"""),
        md(f"""## 3. Reproduce

```bash
# GPU 2: Qwen4-35B-A3B (100% HBM2e, zero CPU PLE offload, MTP k=2, 131K ctx)
docker run -d --init --name qwen4-35b-a3b --device nvidia.com/gpu=2 -p 18082:18082 \\
  -v /path/to/llama-b13876:/opt/llama:ro -v /path/to/qwen4-35b-a3b-gguf:/models:ro \\
  -e LD_LIBRARY_PATH=/opt/llama:/opt/llama/cudart-llama-b13876-bin-ubuntu-cuda-12.8-x64 \\
  {CUDA_DIGEST} \\
  /opt/llama/llama-server -m /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \\
    --mmproj /models/mmproj-BF16.gguf --spec-type draft-mtp --spec-draft-n-max 2 \\
    -t 4 -tb 4 --no-warmup -fit off -ngl 999 -fa on --jinja -kvu -c 131072 -np 4 -b 2048 -ub 2048 \\
    --alias qwen4-35b-a3b --host 0.0.0.0 --port 18082

# GPU 3: Inkling-2-Mini (vLLM SM80 + DSpark k=7, 65K ctx)
docker run -d --init --name inkling-2-mini --device nvidia.com/gpu=3 --shm-size 4g -p 18083:18083 \\
  -v /path/to/Inkling-2-Mini:/models/Inkling-2-Mini:ro \\
  -v /path/to/sm80-patch/inkling2:/usr/local/lib/python3.14/dist-packages/vllm/models/inkling2:ro \\
  {VLLM_DIGEST} \\
  /models/Inkling-2-Mini --served-model-name inkling-2-mini --host 0.0.0.0 --port 18083 \\
    --max-model-len 65536 --max-num-seqs 16 --gpu-memory-utilization 0.90 \\
    --reasoning-parser inkling --limit-mm-per-prompt '{{"image":0}}' \\
    --compilation-config '{{"custom_ops":["none"]}}' \\
    --speculative-config '{{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}}'
```

### Try your own prompt (editable API request)"""),
        code("""import json, urllib.request
PROMPT = "Compare 1-card 80 GiB serving vs 4-card TP4 serving for video captioning pipelines in three bullets."
if LIVE:
    base = os.environ[ENDPOINT_ENV_VAR].rstrip("/")
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 256, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=180).read())
    assert "completion_tokens" in resp.get("usage", {})
    print(resp["choices"][0]["message"]["content"])
else:
    q = json.loads((RECEIPTS / "qwen4-mtp2" / "vision.json").read_text())
    i = json.loads((RECEIPTS / "inkling-dspark7" / "correctness.json").read_text())
    print("LIVE = False | Qwen4 vision:", q, "| Inkling correctness:", f"{i['passed']}/{i['total']}")"""),
        md("""## 4. Appendix

<details>
<summary><strong>Click to expand: Qwen4 PLE lazy-paging note, 64 GiB vs 80 GiB comparison, and Credits</strong></summary>

1. **Qwen4-35B-A3B PLE lazy-paging note:** Removing `-ot "per_layer_token_embd.*=CPU"` placed the entire 35B MoE + 20B PLE + `mmproj` + `131K` KV (`70.6 GiB`) inside `80 GiB` HBM2e, driving `structured` `c=1` to `176.2 tok/s` (`+49%` vs our Dec 4 64 GiB `llama.cpp` run `118.4`) and `15.2K` prefill to `4,017 tok/s` (`+50%` vs `2,686`). Because `--load-mode none --lazy-mode off` was omitted in this `llama-b13876` invocation, coding (`69.2 → 76.3 → 88.0 tok/s` across reps 0–2) still warmed cold PLE pages; adding `--load-mode none --lazy-mode off` (or serving `RadixArk/Qwen4-35B-A3B-NVFP4` via `PixelML/sm80vllm` Humming R9) unlocks full `212+ tok/s` coding and `1,050+ tok/s` `c=16`.
2. **Inkling-2-Mini 64 GiB → 80 GiB VFI uplift:** On the stock `64 GiB / 74 SM / 140 W` Nov 21 run, `Inkling-2-Mini` + `DSpark k=7` measured `189.1` structured / `94.0` prose `tok/s`. On the VFI-unlocked `80 GiB / 180 W` card (using the exact same container + SM80 patch), structured jumped **`+71%` (`323.1 tok/s`)**, prose jumped **`+55%` (`145.9 tok/s`)**, and steady `11.4K` prefill reached **`7,563 tok/s`**.
3. **Credits:** Qwen Team, Unsloth AI, Thinking Machines Lab, vLLM Team, Mistral AI & NVIDIA, Meta (`meta-models`), Inco AI, and `ggml-org`.

</details>"""),
    ]
    execute_and_save(NBS / f"{exp}.ipynb", cells)


def main():
    all_m = {
        "nemo": load_arm(EXP_NEMO, "mtp3", "nospec"),
        "glim": load_arm(EXP_GLIM, "dflash2", "nospec"),
        "qwen4": load_arm(EXP_FLEET, "qwen4-mtp2", "qwen4-nospec"),
        "ink": load_arm(EXP_FLEET, "inkling-dspark7", "inkling-nospec"),
    }
    build_nemochonk(all_m["nemo"])
    build_glimmer(all_m["glim"])
    build_fleet(all_m)
    print("ALL 3 PHASE 3 NOTEBOOKS + CHARTS + READMES BUILT SUCCESSFULLY!")


if __name__ == "__main__":
    main()
