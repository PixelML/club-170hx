#!/usr/bin/env python3
"""Build assets/charts/2026-12-04-qwen4-35b-a3b-1card-sm80-opt-vllm.png from receipts via summarize.py."""
from __future__ import annotations

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize as S

EXP = HERE.name
OUT = HERE.parents[1] / "assets" / "charts" / f"{EXP}.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

S.write_summary_csv()
sb = S.scoreboard()

fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3, figsize=(18.6, 5.6), gridspec_kw={"width_ratios": [1.22, 1.18, 1.24]}
)

# Panel 1: Single-user c=1 decode progression across all 5 milestones
xs = list(range(len(sb)))
c1_meds = [r["c1_med"] for r in sb]
c1_peaks = [r["c1_peak"] for r in sb]
colors = [r["color"] for r in sb]
ax1.bar(xs, c1_meds, width=0.55, color=colors, edgecolor="#222222", linewidth=0.7)
ax1.scatter(xs, c1_peaks, color="#111111", marker="D", s=28, zorder=5, label="prompt peak (code)")
for i, (m, pk) in enumerate(zip(c1_meds, c1_peaks)):
    delta = f"\n({sb[i]['c1_vs_vllm_pct']:+.1f}% vs vLLM0)" if i >= 2 else ""
    ax1.text(
        i, max(m, pk) + 4.0, f"{m:.1f}{delta}",
        ha="center", va="bottom", fontsize=7.5,
        fontweight="bold" if i == len(sb) - 1 else "normal",
    )
ax1.set_xticks(xs, [r["label"] for r in sb], fontsize=7.2)
ax1.set_ylabel("decode tok/s (c=1, 6-prompt median, T=0.7)")
ax1.set_title("Single-User Decode Progression (262K ctx)")
ax1.set_ylim(0, max(c1_peaks) * 1.22)
ax1.grid(axis="y", alpha=0.28)
ax1.legend(fontsize=7.8, loc="upper left")

# Panel 2: bench.py c=1 category breakdown (T=0 greedy: Code, Prose, Structured JSON)
b_runs = [r for r in sb if r["bench"].get("c1")]
cats = [("code", "Code (LRU)"), ("prose", "Prose Essay"), ("struct", "Structured JSON")]
w = 0.24
for i, r in enumerate(b_runs):
    vals = [r["bench"]["c1"][k]["t0"] or 0.0 for k, _ in cats]
    pos = [j + (i - (len(b_runs) - 1) / 2.0) * w for j in range(len(cats))]
    ax2.bar(pos, vals, width=w * 0.90, color=r["color"], edgecolor="#222222", linewidth=0.6, label=r["short"])
    for x, y in zip(pos, vals):
        ax2.text(x, y + 3.0, f"{y:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if i == len(b_runs) - 1 else "normal")
ax2.set_xticks(range(len(cats)), [lbl for _, lbl in cats], fontsize=8.2)
ax2.set_ylabel("decode tok/s (c=1, T=0, 768 tok, 3-rep median)")
ax2.set_title("c=1 Category Breakdown (Code / Prose / Struct)")
ax2.set_ylim(0, max(r["bench"]["c1"]["code"]["t0"] for r in b_runs) * 1.22)
ax2.grid(axis="y", alpha=0.28)
ax2.legend(fontsize=7.6, loc="upper left")

# Panel 3: Batch c=16 decode & 4K / 32K prefill throughput
metrics_p3 = [
    ("c=16 Decode\n(agg tok/s)", lambda r: r["bench"].get("conc", {}).get("c16") or r["c16"]),
    ("Prefill 4K\n(tok/s ÷ 5)", lambda r: r["pf4k"] / 5.0),
    ("Prefill 32K\n(tok/s ÷ 5)", lambda r: r["pf32k"] / 5.0),
]
raw_p3 = [
    lambda r: r["bench"].get("conc", {}).get("c16") or r["c16"],
    lambda r: r["pf4k"],
    lambda r: r["pf32k"],
]
for i, r in enumerate(b_runs):
    vals = [fn(r) for _, fn in metrics_p3]
    raws = [fn(r) for fn in raw_p3]
    pos = [j + (i - (len(b_runs) - 1) / 2.0) * w for j in range(len(metrics_p3))]
    ax3.bar(pos, vals, width=w * 0.90, color=r["color"], edgecolor="#222222", linewidth=0.6, label=r["short"])
    for x, y, raw in zip(pos, vals, raws):
        lbl = f"{raw:,.0f}" if raw >= 1200 else f"{raw:.1f}"
        ax3.text(x, y + 32.0, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i == len(b_runs) - 1 else "normal")
ax3.set_xticks(range(len(metrics_p3)), [m[0] for m in metrics_p3], fontsize=8.0)
ax3.set_ylabel("c=16 tok/s  |  prefill tok/s scaled ÷5")
ax3.set_title("Batch c=16 Decode & 4K / 32K Prefill")
ax3.set_ylim(0, max(r["pf32k"] / 5.0 for r in b_runs) * 1.24)
ax3.grid(axis="y", alpha=0.28)
ax3.legend(fontsize=7.6, loc="upper left")

fig.suptitle(
    "Qwen/Qwen4-35B-A3B on 1× NVIDIA CMP 170HX (64 GiB, sm_80, 140 W TDP, 262,144 Context)",
    fontsize=11.5, fontweight="bold", y=0.99,
)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT, dpi=180)
print("Saved chart ->", OUT)
