#!/usr/bin/env python3
"""Writing-speed check: one prose answer and one code answer, thinking off.
Decode speed = tokens after the first one / time after the first one (streamed), median over runs.
Usage: qwen4-bench.py [--url http://127.0.0.1:1301] [--runs 3] [--label NAME]"""
import argparse, json, statistics, time, urllib.request

PROMPTS = {
    "prose": "Explain to a homeowner how a heat pump heats and cools a house, in about 500 words.",
    "code": "Write a Python script that cleans up a messy CSV spreadsheet with pandas: trims whitespace, "
            "normalises column names, parses dates, removes duplicate rows, fills missing numbers with the "
            "column median, and writes a cleaned CSV. Include a main() and argparse. Code only.",
}


def run(url, prompt, max_tokens=700):
    body = json.dumps({"model": "qwen4", "stream": True, "max_tokens": max_tokens, "reasoning_effort": "none",
                       "stream_options": {"include_usage": True},
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; chunks = 0; usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    chunks += 1
                    if first is None:
                        first = time.perf_counter()
    end = time.perf_counter()
    n = (usage or {}).get("completion_tokens") or chunks
    return (n - 1) / (end - first) if first and end > first else 0.0, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:1301")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    run(a.url, "Say ok.", 8)  # warm-up
    out = {}
    for name, p in PROMPTS.items():
        speeds = []
        for _ in range(a.runs):
            s, n = run(a.url, p)
            speeds.append(s)
        out[name] = statistics.median(speeds)
        print(f"{a.label:24s} {name:5s} {out[name]:7.1f} tok/s  (runs: {', '.join(f'{x:.0f}' for x in speeds)}; {n} tokens)")


if __name__ == "__main__":
    main()
