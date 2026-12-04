#!/usr/bin/env python3
"""Hill-climb A/B harness for Qwen4-35B-A3B (6-prompt c1 median, c16, prefill 4K/32K, TTFT, long ctx needles, GPU telemetry)."""
import argparse, json, os, random, statistics, string, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()


def gpu_telemetry():
    try:
        out = subprocess.check_output(
            "nvidia-smi --query-gpu=memory.used,power.draw,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,temperature.gpu --format=csv,noheader,nounits",
            shell=True, text=True,
        ).strip()
        vals = [x.strip() for x in out.split(",")]
        return {
            "vram_used_mib": float(vals[0]),
            "vram_used_gib": round(float(vals[0]) / 1024.0, 2),
            "power_w": float(vals[1]),
            "clock_sm_mhz": int(vals[2]),
            "clock_max_sm_mhz": int(vals[3]),
            "clock_mem_mhz": int(vals[4]),
            "clock_max_mem_mhz": int(vals[5]),
            "temp_c": int(vals[6]),
        }
    except Exception as e:
        return {"telemetry_error": str(e)}


def chat(base_url, model, prompt, max_tokens, temperature=0.7, seed=None, timeout=3600):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    text = []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    if t_first is None:
                        t_first = time.monotonic()
                    text.append(piece)
    t_end = time.monotonic()
    ct, pt = usage.get("completion_tokens"), usage.get("prompt_tokens")
    if t_first is None:
        t_first = t_end
    decode = (ct - 1) / (t_end - t_first) if ct and ct > 1 and t_end > t_first else None
    return {
        "ttft": t_first - t0,
        "decode": decode,
        "completion_tokens": ct,
        "prompt_tokens": pt,
        "wall": t_end - t0,
        "t0": t0,
        "t_end": t_end,
        "text": "".join(text),
    }


def looping(text, n=8, thresh=0.5):
    w = text.split()
    grams = [tuple(w[i : i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


def document(tokens, seed, needles=3):
    rng = random.Random(seed)
    n_words = int(tokens * 0.95)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--prefill", default="4096,32768")
    ap.add_argument("--long", default="")
    ap.add_argument("--ledger", default="/models/qwen4-35b-a3b/receipts/ledger.jsonl")
    ap.add_argument("--startup-s", type=float, default=None)
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    res = {"name": a.name, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "notes": a.notes}
    if a.startup_s is not None:
        res["startup_s"] = round(a.startup_s, 2)
    flags = []
    peak_vram_mib = 0.0
    peak_power_w = 0.0

    def sample_tel():
        nonlocal peak_vram_mib, peak_power_w
        t = gpu_telemetry()
        peak_vram_mib = max(peak_vram_mib, t.get("vram_used_mib", 0.0))
        peak_power_w = max(peak_power_w, t.get("power_w", 0.0))
        return t

    chat(a.url, a.model, "Say hello.", 16, temperature=0.0)
    sample_tel()
    r = chat(a.url, a.model, "Reply with the single word: ready", 8, temperature=0.0)
    res["ttft_short_ms"] = round(r["ttft"] * 1000, 1)

    c1 = []
    for i in range(a.reps):
        r = chat(a.url, a.model, PROMPTS[i % len(PROMPTS)], 512, temperature=0.7, seed=100 + i)
        sample_tel()
        if r["decode"]:
            c1.append(round(r["decode"], 2))
        if looping(r["text"]):
            flags.append("LOOP")
    res["c1_decode"] = round(statistics.median(c1), 2) if c1 else None
    res["c1_all"] = c1
    print(f"[{a.name}] c1_decode={res['c1_decode']} all={c1}", flush=True)

    if a.conc > 1:
        with ThreadPoolExecutor(a.conc) as ex:
            rs = list(ex.map(lambda i: chat(a.url, a.model, PROMPTS[i % len(PROMPTS)], 512, temperature=0.7, seed=500 + i), range(a.conc)))
        sample_tel()
        toks = sum((x["completion_tokens"] or 0) for x in rs)
        wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
        res[f"c{a.conc}_aggregate"] = round(toks / wall, 2)
        print(f"[{a.name}] c{a.conc}_aggregate={res[f'c{a.conc}_aggregate']}", flush=True)

    if a.prefill:
        for L in [int(x) for x in a.prefill.split(",") if x.strip()]:
            prompt, _ = document(L, seed=L)
            r = chat(a.url, a.model, prompt, 1, temperature=0.0)
            sample_tel()
            res[f"prefill_{L}"] = round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None
            res[f"prefill_{L}_tokens"] = r["prompt_tokens"]
            print(f"[{a.name}] prefill_{L}={res[f'prefill_{L}']} ({r['prompt_tokens']} tok)", flush=True)

    if a.long:
        res["long"] = {}
        for L in [int(x) for x in a.long.split(",") if x.strip()]:
            prompt, codes = document(L, seed=7 + L)
            r = chat(a.url, a.model, prompt, 256, temperature=0.0)
            sample_tel()
            entry = {
                "prompt_tokens": r["prompt_tokens"],
                "ttft_s": round(r["ttft"], 2),
                "prefill_tok_s": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None,
                "decode_tok_s": round(r["decode"], 2) if r["decode"] else None,
                "needles": f"{sum(c in r['text'] for c in codes)}/{len(codes)}",
                "reply_head": r["text"][:200],
            }
            res["long"][str(L)] = entry
            print(f"[{a.name}] long_{L}={entry}", flush=True)

    tel_end = sample_tel()
    res["vram_peak_gib"] = round(peak_vram_mib / 1024.0, 2)
    res["power_peak_w"] = round(peak_power_w, 2)
    res["telemetry"] = tel_end
    res["flags"] = sorted(set(flags))
    res["ok"] = not bool(flags)

    os.makedirs(os.path.dirname(a.ledger), exist_ok=True)
    with open(a.ledger, "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
