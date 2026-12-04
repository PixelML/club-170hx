#!/usr/bin/env python3
"""Load all Qwen4-35B-A3B 1-card CMP 170HX (sm_80) receipts into plain Python structures."""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "receipts"

HARDWARE_DESC = (
    "1x NVIDIA CMP 170HX 64 GiB (GA100, sm_80, 74 SMs) @ 140 W TDP cap, "
    "1,380–1,410 MHz SM / 1,728 MHz active HBM2e (1,458 MHz NVML max), 1,600.12 GB/s D2D copy BW"
)


def load_ledger() -> list[dict]:
    return [json.loads(line) for line in (R / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def ledger_by_name() -> dict[str, dict]:
    return {row["name"]: row for row in load_ledger()}


def parse_bench(fname: str) -> dict:
    p = R / fname
    if not p.is_file():
        return {}
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    out: dict = {"c1": {}, "conc": {}, "prefill": {}}
    for case in ("code", "prose", "struct"):
        t0 = [r["decode_tok_s"] for r in rows if r.get("suite") == "c1" and r.get("case") == case and r.get("temperature") == 0.0]
        t7 = [r["decode_tok_s"] for r in rows if r.get("suite") == "c1" and r.get("case") == case and r.get("temperature") == 0.7]
        all_v = t0 + t7
        out["c1"][case] = {
            "t0": round(st.median(t0), 2) if t0 else None,
            "t07": round(st.median(t7), 2) if t7 else None,
            "pooled": round(st.median(all_v), 2) if all_v else None,
        }
    for c in (1, 4, 8, 16):
        vs = [r["decode_tok_s"] for r in rows if r.get("suite") == "conc" and r.get("concurrency") == c]
        if vs:
            out["conc"][f"c{c}"] = round(st.median(vs), 2)
    for k, tag in (("4k", "tok4096"), ("32k", "tok32768")):
        vs = [r["prefill_tok_s"] for r in rows if r.get("suite") == "prefill" and r.get("case") == tag]
        if vs:
            out["prefill"][k] = round(st.median(vs), 1)
    return out


def parse_gsm8k(fname: str) -> dict:
    p = R / fname
    if not p.is_file():
        return {}
    rows = sorted([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()], key=lambda r: r["idx"])
    res = {"n": len(rows)}
    if len(rows) >= 50:
        h50 = sum(int(bool(r["hit"])) for r in rows[:50])
        res["gsm8k_50"] = f"{h50}/50"
        res["gsm8k_50_pct"] = round(2.0 * h50, 1)
    if len(rows) >= 100:
        h100 = sum(int(bool(r["hit"])) for r in rows[:100])
        res["gsm8k_100"] = f"{h100}/100"
        res["gsm8k_100_pct"] = round(1.0 * h100, 1)
    return res


MILESTONES = [
    {
        "id": "llama-b12973-mtp",
        "label": "llama.cpp b12973\n(UD-Q4_K_XL,\nMTP k=2)",
        "short": "llama.cpp b12973 (MTP k=2)",
        "color": "#7f8c8d",
        "ledger_runs": ["llama-b12973-mtp"],
        "bench_file": "llama-b12973-mtp.jsonl",
        "gsm_file": "gsm8k-llama-b12973-mtp.jsonl",
    },
    {
        "id": "vllm-base",
        "label": "vLLM Base\n(NVFP4 Marlin,\nk=0)",
        "short": "vLLM SM80 Base (k=0)",
        "color": "#5b8def",
        "ledger_runs": ["vllm-base"],
        "bench_file": "bench-vllm-base.jsonl",
        "gsm_file": "gsm8k-vllm-base.jsonl",
    },
    {
        "id": "r1-mtp-k2",
        "label": "Round 1\n(Warm JIT +\nMTP k=2)",
        "short": "R1 Warm JIT + MTP k=2",
        "color": "#f2a33a",
        "ledger_runs": ["r1-mtp-k2"],
        "bench_file": None,
        "gsm_file": "gsm8k-r1-best.jsonl",
    },
    {
        "id": "r2-best",
        "label": "Round 2\n(Humming R9\n0-ULP + k=2)",
        "short": "R2 Humming R9 0-ULP",
        "color": "#8e6bbf",
        "ledger_runs": ["r2-02b-humming-r9-prepack", "r2-best"],
        "bench_file": None,
        "gsm_file": "gsm8k-r2-best.jsonl",
    },
    {
        "id": "vllm-sm80-best",
        "label": "SM80 Best\n(+ 8K Chunk,\nClean Tree)",
        "short": "vLLM SM80 Best",
        "color": "#1f9d55",
        "ledger_runs": ["r4-03-prefill-8k", "vllm-sm80-best"],
        "bench_file": "bench-vllm-sm80-best.jsonl",
        "gsm_file": "gsm8k-vllm-sm80-best.jsonl",
    },
]


def scoreboard() -> list[dict]:
    by = ledger_by_name()
    base_c1 = by["vllm-base"]["c1_decode"]
    out = []
    for m in MILESTONES:
        present = [by[k] for k in m["ledger_runs"] if k in by and by[k].get("ok")]
        primary = by.get(m["id"]) or present[-1]
        c1_med = round(st.median(r["c1_decode"] for r in present), 2)
        c1_peak = round(max(max(r.get("c1_all") or [r["c1_decode"]]) for r in present), 2)
        c16 = round(st.median(r["c16_aggregate"] for r in present), 2)
        pf4k = round(st.median(r["prefill_4096"] for r in present), 1)
        pf32k = round(st.median(r["prefill_32768"] for r in present), 1)
        bench = parse_bench(m["bench_file"]) if m["bench_file"] else {}
        gsm = parse_gsm8k(m["gsm_file"]) if m["gsm_file"] else {}
        out.append({
            "id": m["id"],
            "label": m["label"],
            "short": m["short"],
            "color": m["color"],
            "startup_s": primary.get("startup_s"),
            "ttft_ms": primary.get("ttft_short_ms"),
            "c1_med": c1_med,
            "c1_peak": c1_peak,
            "c1_vs_vllm_pct": round((c1_med / base_c1 - 1.0) * 100.0, 1),
            "c16": c16,
            "pf4k": pf4k,
            "pf32k": pf32k,
            "kv_tokens": primary.get("kv_cache_tokens"),
            "vram_gib": primary.get("vram_peak_gib"),
            "power_w": primary.get("power_peak_w"),
            "long": primary.get("long", {}),
            "bench": bench,
            "gsm": gsm,
        })
    return out


def write_summary_csv() -> Path:
    sb = scoreboard()
    out_path = R / "summary.csv"
    fields = [
        "milestone", "startup_s", "c1_panel_med_tok_s", "c1_panel_peak_tok_s",
        "bench_code_t0_tok_s", "bench_prose_t0_tok_s", "bench_struct_t0_tok_s",
        "bench_c16_tok_s", "hc_c16_tok_s", "prefill_4k_tok_s", "prefill_32k_tok_s",
        "long_131k_pf_tok_s", "long_131k_dec_tok_s", "long_131k_needles",
        "long_231k_pf_tok_s", "long_231k_dec_tok_s", "long_231k_needles",
        "gsm8k_50", "gsm8k_100", "kv_cache_tokens", "vram_peak_gib",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in sb:
            b = r["bench"]
            c1b = b.get("c1", {})
            lg = r["long"] or {}
            l131 = lg.get("131072", {})
            l231 = lg.get("231000", {})
            w.writerow({
                "milestone": r["id"],
                "startup_s": r["startup_s"],
                "c1_panel_med_tok_s": r["c1_med"],
                "c1_panel_peak_tok_s": r["c1_peak"],
                "bench_code_t0_tok_s": c1b.get("code", {}).get("t0", ""),
                "bench_prose_t0_tok_s": c1b.get("prose", {}).get("t0", ""),
                "bench_struct_t0_tok_s": c1b.get("struct", {}).get("t0", ""),
                "bench_c16_tok_s": b.get("conc", {}).get("c16", ""),
                "hc_c16_tok_s": r["c16"],
                "prefill_4k_tok_s": r["pf4k"],
                "prefill_32k_tok_s": r["pf32k"],
                "long_131k_pf_tok_s": l131.get("prefill_tok_s", ""),
                "long_131k_dec_tok_s": l131.get("decode_tok_s", ""),
                "long_131k_needles": l131.get("needles", ""),
                "long_231k_pf_tok_s": l231.get("prefill_tok_s", ""),
                "long_231k_dec_tok_s": l231.get("decode_tok_s", ""),
                "long_231k_needles": l231.get("needles", ""),
                "gsm8k_50": r["gsm"].get("gsm8k_50", ""),
                "gsm8k_100": r["gsm"].get("gsm8k_100", ""),
                "kv_cache_tokens": r["kv_tokens"] or "",
                "vram_peak_gib": r["vram_gib"] or "",
            })
    return out_path


if __name__ == "__main__":
    p = write_summary_csv()
    print("Wrote", p)
    for row in scoreboard():
        print(row["id"], "c1=", row["c1_med"], "c16=", row["c16"], "pf4k=", row["pf4k"], "pf32k=", row["pf32k"], "gsm=", row["gsm"])
