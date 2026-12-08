#!/usr/bin/env python3
"""Reproducible OpenAI-compatible decode, concurrency, and prefill benchmark for spark-ergo."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
from typing import Any
import urllib.request


def _fetch_metrics(base_url: str) -> dict[str, float]:
    url = base_url.rstrip("/") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if "spec_decode" in line or "generation_tokens_total" in line:
            m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+-]+)$", line.strip())
            if m:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def _stream_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: int = 300,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    chunks = 0
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices and choices[0].get("text"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
    total_s = time.perf_counter() - t0
    comp_toks = int(usage.get("completion_tokens") or chunks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    decode_s = max(total_s - (ttft or 0.0), 1e-6)
    decode_toks = max(comp_toks - 1, 1)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft if ttft is not None else total_s, 4),
        "total_s": round(total_s, 4),
        "e2e_tok_s": round(comp_toks / max(total_s, 1e-6), 2),
        "decode_tok_s": round(decode_toks / decode_s, 2),
    }


def _bench_concurrency(
    base_url: str,
    model: str,
    concurrency: int,
    max_tokens: int,
) -> dict[str, Any]:
    prompts = [
        (
            f"Request #{i}: Write a clean, idiomatic C++20 lock-free ring buffer "
            "implementation with acquire/release atomics, bounded capacity, and "
            "a brief explanation of memory ordering choices.\n\n```cpp\n"
        )
        for i in range(concurrency)
    ]
    m_before = _fetch_metrics(base_url)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(_stream_completion, base_url, model, p, max_tokens)
            for p in prompts
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    m_after = _fetch_metrics(base_url)

    tot_comp = sum(r["completion_tokens"] for r in results)
    mean_ttft = sum(r["ttft_s"] for r in results) / len(results)
    mean_decode = sum(r["decode_tok_s"] for r in results) / len(results)
    agg_tok_s = tot_comp / max(wall_s, 1e-6)

    spec_delta: dict[str, float] = {}
    for k, v in m_after.items():
        if "spec_decode" in k:
            d = v - m_before.get(k, 0.0)
            if d > 0:
                spec_delta[k] = round(d, 2)

    result: dict[str, Any] = {
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": tot_comp,
        "aggregate_tok_s": round(agg_tok_s, 2),
        "mean_per_req_decode_tok_s": round(mean_decode, 2),
        "mean_ttft_s": round(mean_ttft, 4),
        "spec_metrics_delta": spec_delta,
        "requests": results,
    }
    drafts = spec_delta.get("vllm:spec_decode_num_drafts_total", 0.0)
    if drafts > 0:
        accepted = spec_delta.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
        result["ms_per_step"] = round((wall_s - mean_ttft) * 1000 / (drafts / concurrency), 2)
        result["tokens_per_step"] = round(1.0 + accepted / drafts, 2)
    return result


def _bench_prefill(
    base_url: str,
    model: str,
    target_tokens: int,
    run_id: int,
) -> dict[str, Any]:
    # Unique prefix prevents cross-run prefix-cache hits when measuring cold prefill.
    filler = "Systems telemetry packet check ring fabric latency bandwidth memory alignment. "
    approx_words = max(32, int(target_tokens * 0.72))
    unit_words = len(filler.split())
    reps = max(1, approx_words // unit_words)
    prompt = f"[cold-prefill-bench-id-{run_id}-{int(time.time())}] " + (filler * reps) + "\nSummary:"
    res = _stream_completion(base_url, model, prompt, max_tokens=16)
    ptoks = res["prompt_tokens"] or target_tokens
    prefill_tok_s = round(ptoks / max(res["ttft_s"], 1e-6), 1)
    return {
        "target_tokens": target_tokens,
        "actual_prompt_tokens": ptoks,
        "ttft_s": res["ttft_s"],
        "prefill_tok_s": prefill_tok_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark spark-ergo decode and prefill throughput.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--concurrencies", default="1,4,8")
    ap.add_argument("--prefills", default="512,2048,8192")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    # Short warmup (uncached)
    _stream_completion(args.base_url, args.model, "Warmup: count 1 2 3 4 5.", max_tokens=16)

    decode_runs = []
    for c_str in [s.strip() for s in args.concurrencies.split(",") if s.strip()]:
        c = int(c_str)
        r = _bench_concurrency(args.base_url, args.model, c, args.decode_tokens)
        decode_runs.append(r)
        step_metrics = ""
        if "ms_per_step" in r:
            step_metrics = f"  {r['ms_per_step']} ms/step  {r['tokens_per_step']} tok/step"
        print(
            f"[decode c={c}] agg={r['aggregate_tok_s']} tok/s  "
            f"per_req={r['mean_per_req_decode_tok_s']} tok/s  "
            f"ttft={r['mean_ttft_s']}s  wall={r['wall_s']}s  spec={r['spec_metrics_delta']}{step_metrics}",
            flush=True,
        )

    prefill_runs = []
    for idx, p_str in enumerate([s.strip() for s in args.prefills.split(",") if s.strip()]):
        p = int(p_str)
        r = _bench_prefill(args.base_url, args.model, p, idx)
        prefill_runs.append(r)
        print(
            f"[prefill ~{p}] actual={r['actual_prompt_tokens']} toks  "
            f"ttft={r['ttft_s']}s  prefill={r['prefill_tok_s']} tok/s",
            flush=True,
        )

    report = {
        "model": args.model,
        "decode": decode_runs,
        "prefill": prefill_runs,
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
