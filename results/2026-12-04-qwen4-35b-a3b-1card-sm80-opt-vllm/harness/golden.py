#!/usr/bin/env python3
"""16 T=0 completions golden gate (8 prompts @ c=1 + 8 prompts @ c=8), exact byte-equal check."""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:18000/v1/chat/completions"
MODEL = sys.argv[4] if len(sys.argv) > 4 else "qwen4"
P = [
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and 3 doctests.",
    "Explain why the sky is blue to a ten-year-old, in two short paragraphs.",
    "Write a short story opening (about 150 words) about a lighthouse keeper who finds a strange radio.",
    "List the planets of the solar system with one fact about each, as a markdown table.",
    "Implement a thread-safe LRU cache class in Python with get and put methods.",
    "Summarize the main causes of the French Revolution in about 120 words.",
    'Return JSON only: {"name": ..., "age": ..., "skills": [...]} for a fictional senior Rust engineer.',
    "Solve step by step: A train travels 240 km in 3 hours, then 180 km in 2 hours. What is its average speed?",
]


def chat(p, n):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": p}],
        "max_tokens": n,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "seed": 42,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=600) as f:
        return json.loads(f.read())["choices"][0]["message"].get("content") or ""


def run():
    out = {"c1": [chat(p, 256) for p in P]}
    with ThreadPoolExecutor(8) as ex:
        out["c8"] = list(ex.map(lambda p: chat(p, 128), P))
    return out


mode, path = sys.argv[1], sys.argv[2]
cur = run()
if mode == "gen":
    json.dump(cur, open(path, "w"), indent=1)
    print("golden written", path, "total=", 2 * len(P))
    sys.exit(0)
ref = json.load(open(path))
bad = 0
for k in ("c1", "c8"):
    for i, (a, b) in enumerate(zip(ref[k], cur[k])):
        if a != b:
            bad += 1
            j = next((x for x in range(min(len(a), len(b))) if a[x] != b[x]), min(len(a), len(b)))
            print(f"MISMATCH {k}[{i}] at char {j}: ref={a[max(0,j-30):j+40]!r} got={b[max(0,j-30):j+40]!r}")
print(f"golden mismatches={bad}/{2*len(P)}")
sys.exit(1 if bad else 0)
