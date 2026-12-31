#!/usr/bin/env python3
"""Standardized 1-card MTP benchmark harness for club-170hx (OpenAI /v1/chat/completions)."""
import argparse, base64, concurrent.futures, json, statistics, struct, subprocess, time, urllib.request, zlib
from pathlib import Path

PROMPTS = {
    "structured": "Count from 1 to 200, outputting one JSON object per line with keys n and square. Start immediately with {\"n\": 1, \"square\": 1}.",
    "coding": "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and hash map, including full type annotations, get, put, delete, resize, and unit tests. Output only Python code.",
    "prose": "Write a detailed technical essay explaining how modern high-bandwidth memory (HBM2e and HBM3) architectures, stacked DRAM dies, through-silicon vias, and wide memory interfaces transform large language model inference bottlenecks compared to GDDR6X.",
}

CORRECT_CASES = [
    ("What is 17 * 23? Answer with the number only.", "391"),
    ("What is the capital of Australia? One word.", "Canberra"),
    ("A train leaves at 09:40 and arrives at 13:15. How many minutes is the trip? Answer with the number only.", "215"),
    ("Is 97 a prime number? Answer Yes or No only.", "Yes"),
    ("Write the word ELEPHANT backwards in uppercase letters only.", "TNAHPELE"),
]

def gpu_temp(gpu_idx: int) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=temperature.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())

def cool_wait(gpu_idx: int, target_c: int = 74, max_wait_s: int = 60) -> int:
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        t = gpu_temp(gpu_idx)
        if t <= target_c:
            return t
        time.sleep(2)
    return gpu_temp(gpu_idx)

def chat_stream(base_url: str, model: str, messages, max_tokens: int = 256, temperature: float = 0.0, extra_body=None):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        body.update(extra_body)
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content = []
    reasoning = []
    usage = None
    timings = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    content.append(c)
                if r:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    reasoning.append(r)
    total_s = time.perf_counter() - t0
    if ttft is None:
        ttft = total_s
    comp_toks = (usage or {}).get("completion_tokens")
    prompt_toks = (usage or {}).get("prompt_tokens")
    if comp_toks is None and timings:
        comp_toks = timings.get("predicted_n")
    if prompt_toks is None and timings:
        prompt_toks = timings.get("prompt_n")
    dec_s = max(total_s - ttft, 1e-6)
    tok_s = ((comp_toks - 1) / dec_s) if (comp_toks and comp_toks > 1) else ((comp_toks or 0) / max(total_s, 1e-6))
    return {
        "content": "".join(content),
        "reasoning_chars": len("".join(reasoning)),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": ttft,
        "total_s": total_s,
        "decode_s": dec_s,
        "tok_s": tok_s,
        "timings": timings,
    }

def make_test_png_b64() -> str:
    w, h = 256, 128
    rows = []
    for _ in range(h):
        row = bytearray([0])
        for x in range(w):
            row.extend((220, 30, 30) if x < w // 2 else (30, 80, 230))
        rows.append(bytes(row))
    raw = b"".join(rows)
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")

def make_novel_prompt(target_tokens: int, seed: int) -> str:
    topics = [
        "interconnect", "memory", "scheduler", "compiler", "pipeline", "telemetry",
        "quantizer", "allocator", "router", "cache", "decoder", "encoder",
        "matrix", "tensor", "kernel", "bandwidth", "latency", "throughput",
        "voltage", "thermal", "cluster", "packet", "buffer", "register",
    ]
    parts = [f"Document {seed} technical audit log."]
    n_sentences = max(20, int(target_tokens / 18))
    for i in range(n_sentences):
        a = topics[(i * 7 + seed * 3) % len(topics)]
        b = topics[(i * 11 + seed * 5 + 1) % len(topics)]
        c = topics[(i * 13 + seed * 7 + 2) % len(topics)]
        parts.append(f"Record {seed}-{i:04d}: subsystem {a} transferred {100 + ((i * 37 + seed) % 899)} blocks to {b} via {c} with checksum {(i * 9973 + seed * 31) % 99991:05d}.")
    parts.append("Respond with the single word OK.")
    return " ".join(parts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-think-kwarg", default="")
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--concs", default="1,4")
    ap.add_argument("--prefill", default="2000,8000")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--skip-correct", action="store_true")
    ap.add_argument("--skip-prefill", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = json.loads(args.no_think_kwarg) if args.no_think_kwarg else {}

    tel_f = open(out_dir / "telemetry.csv", "w")
    tel_proc = subprocess.Popen(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=timestamp,index,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total,clocks.sm,clocks.mem", "--format=csv", "-l", "2"],
        stdout=tel_f, stderr=subprocess.STDOUT,
    )
    try:
        if not args.skip_correct:
            cool_wait(args.gpu)
            cases = []
            for q, exp in CORRECT_CASES:
                r = chat_stream(args.url, args.model, [{"role": "user", "content": q}], max_tokens=512, temperature=0.0, extra_body=extra)
                ok = exp.lower() in r["content"].lower()
                cases.append({"prompt": q, "expect": exp, "content": r["content"].strip(), "reasoning_chars": r["reasoning_chars"], "completion_tokens": r["completion_tokens"], "pass": ok})
            passed = sum(1 for c in cases if c["pass"])
            (out_dir / "correctness.json").write_text(json.dumps({"cases": cases, "passed": passed, "total": len(cases)}, indent=2))
            print(f"[{args.model} GPU{args.gpu}] correctness: {passed}/{len(cases)}", flush=True)

        for c in [int(x) for x in args.concs.split(",") if x.strip()]:
            n_reps = 3 if c == 1 else 2
            for name, prompt in PROMPTS.items():
                cool_wait(args.gpu)
                runs = []
                for rep in range(n_reps):
                    t_wall0 = time.perf_counter()
                    if c == 1:
                        res = [chat_stream(args.url, args.model, [{"role": "user", "content": f"[Run {rep}] " + prompt}], max_tokens=args.max_tokens, temperature=0.0, extra_body=extra)]
                    else:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                            futs = [
                                ex.submit(chat_stream, args.url, args.model, [{"role": "user", "content": f"[Session {rep}-{k}] " + prompt}], args.max_tokens, 0.0, extra_body=extra)
                                for k in range(c)
                            ]
                            res = [f.result() for f in futs]
                    wall = time.perf_counter() - t_wall0
                    tot_comp = sum((r["completion_tokens"] or 0) for r in res)
                    agg_tok_s = tot_comp / max(wall, 1e-6) if c > 1 else None
                    per_stream = statistics.median([r["tok_s"] for r in res])
                    d_acc = [r["timings"].get("draft_n_accepted") for r in res if r.get("timings") and r["timings"].get("draft_n_accepted") is not None]
                    d_tot = [r["timings"].get("draft_n") for r in res if r.get("timings") and r["timings"].get("draft_n")]
                    acc_ratio = (sum(d_acc) / sum(d_tot)) if (d_acc and d_tot and sum(d_tot) > 0) else None
                    nat_vals = [r["timings"]["predicted_per_second"] for r in res if r.get("timings") and r["timings"].get("predicted_per_second")]
                    runs.append({
                        "rep": rep,
                        "wall_s": wall,
                        "tok_s": per_stream,
                        "aggregate_tok_s": agg_tok_s,
                        "ttft_s": statistics.median([r["ttft_s"] for r in res]),
                        "completion_tokens": tot_comp,
                        "accept_ratio": acc_ratio,
                        "draft_n": sum(d_tot) if d_tot else None,
                        "draft_n_accepted": sum(d_acc) if d_acc else None,
                        "native_tok_s": statistics.median(nat_vals) if nat_vals else None,
                    })
                med_tok = statistics.median([r["tok_s"] for r in runs])
                agg_med = statistics.median([r["aggregate_tok_s"] for r in runs]) if c > 1 else None
                acc_vals = [r["accept_ratio"] for r in runs if r["accept_ratio"] is not None]
                nat_meds = [r["native_tok_s"] for r in runs if r["native_tok_s"] is not None]
                rec = {
                    "phase": f"{name}-c{c}",
                    "concurrency": c,
                    "tok_s_median": med_tok,
                    "aggregate_tok_s_median": agg_med,
                    "ttft_median_s": statistics.median([r["ttft_s"] for r in runs]),
                    "accept_ratio_median": statistics.median(acc_vals) if acc_vals else None,
                    "native_tok_s_median": statistics.median(nat_meds) if nat_meds else None,
                    "runs": runs,
                }
                (out_dir / f"decode-{name}-c{c}.json").write_text(json.dumps(rec, indent=2))
                agg_s = f"{agg_med:.1f}" if agg_med is not None else "None"
                acc_s = f"{rec['accept_ratio_median']:.3f}" if rec["accept_ratio_median"] is not None else "None"
                print(f"[{args.model} GPU{args.gpu}] {name} c={c}: med={med_tok:.1f} agg={agg_s} acc={acc_s}", flush=True)

        if not args.skip_prefill:
            pf_rows = []
            for target in [int(x) for x in args.prefill.split(",") if x.strip()]:
                for rep in range(2):
                    cool_wait(args.gpu)
                    txt = make_novel_prompt(target, seed=target * 10 + rep + 1)
                    r = chat_stream(args.url, args.model, [{"role": "user", "content": txt}], max_tokens=1, temperature=0.0, extra_body=extra)
                    ptok = r["prompt_tokens"] or target
                    pf_tok_s = ptok / max(r["ttft_s"], 1e-6)
                    pf_rows.append({"target": target, "rep": rep, "prompt_tokens": ptok, "ttft_s": r["ttft_s"], "prefill_tok_s": pf_tok_s, "timings": r["timings"]})
            (out_dir / "prefill.json").write_text(json.dumps({"results": pf_rows}, indent=2))
            for target in sorted({x["target"] for x in pf_rows}):
                med = statistics.median([x["prefill_tok_s"] for x in pf_rows if x["target"] == target])
                print(f"[{args.model} GPU{args.gpu}] prefill {target}: {med:.1f} tok/s", flush=True)

        if args.vision:
            cool_wait(args.gpu)
            b64 = make_test_png_b64()
            vmsg = [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "What two colors appear on the left half and right half of this image? Answer concisely."},
                ],
            }]
            vr = chat_stream(args.url, args.model, vmsg, max_tokens=256, temperature=0.0, extra_body=extra)
            vok = ("red" in vr["content"].lower()) and ("blue" in vr["content"].lower())
            (out_dir / "vision.json").write_text(json.dumps({"pass": vok, "content": vr["content"].strip(), "ttft_s": vr["ttft_s"], "completion_tokens": vr["completion_tokens"]}, indent=2))
            print(f"[{args.model} GPU{args.gpu}] vision: {'PASS' if vok else 'FAIL'} -> {vr['content'].strip()[:120]}", flush=True)

        (out_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    finally:
        tel_proc.terminate()
        tel_proc.wait(timeout=5)
        tel_f.close()

if __name__ == "__main__":
    main()
