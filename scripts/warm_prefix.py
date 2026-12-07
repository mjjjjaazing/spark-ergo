#!/usr/bin/env python3
"""Warm vLLM's automatic prefix cache after cluster startup or on a periodic keep-alive.

Sends a lightweight ``max_tokens=1`` prefill request for a user-supplied system prompt
or OpenAI chat messages JSON file (kept locally outside git) so interactive sessions
never suffer a cold multi-ten-second prefill after a server restart.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def wait_for_server(base_url: str, timeout_s: float = 300.0, poll_s: float = 3.0) -> float:
    url = base_url.rstrip("/") + "/v1/models"
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return time.perf_counter() - t0
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for {url}")


def load_messages(system_prompt_file: Path | None, messages_json: Path | None) -> list[dict[str, Any]]:
    if messages_json is not None:
        data = json.loads(messages_json.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("messages"), list):
            return list(data["messages"])
        if isinstance(data, list):
            return list(data)
        raise ValueError(f"Expected list or {{'messages': [...]}} in {messages_json}")
    if system_prompt_file is not None:
        text = system_prompt_file.read_text(encoding="utf-8")
        return [
            {"role": "system", "content": text},
            {"role": "user", "content": "ok"},
        ]
    raise ValueError("Provide either --system-prompt-file or --messages-json")


def warm_once(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    api_key: str = "EMPTY",
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    usage = body.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or 0)
    cold_tokens = max(prompt_tokens - cached_tokens, 0)
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cold_tokens": cold_tokens,
        "elapsed_s": round(elapsed_s, 3),
        "prefill_tok_s": round(cold_tokens / max(elapsed_s, 1e-6), 1) if cold_tokens else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Warm vLLM prefix cache for long system prompts.")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://192.0.2.71:8000)")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--system-prompt-file", type=Path, default=None, help="Path to local text file for system prompt")
    parser.add_argument("--messages-json", type=Path, default=None, help="Path to local JSON messages array or payload")
    parser.add_argument("--api-key", default="EMPTY", help="Bearer API key")
    parser.add_argument("--wait-ready", action="store_true", help="Wait for /v1/models before warming")
    parser.add_argument("--wait-timeout-s", type=float, default=300.0, help="Max seconds to wait for readiness")
    parser.add_argument("--interval-s", type=float, default=0.0, help="If >0, repeat every N seconds as keep-alive")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    messages = load_messages(args.system_prompt_file, args.messages_json)
    if args.wait_ready:
        waited = wait_for_server(args.base_url, timeout_s=args.wait_timeout_s)
        if not args.json:
            print(f"[warm-prefix] server ready after {waited:.1f}s", flush=True)

    while True:
        res = warm_once(args.base_url, args.model, messages, api_key=args.api_key)
        if args.json:
            print(json.dumps(res), flush=True)
        else:
            print(
                f"[warm-prefix] prompt={res['prompt_tokens']} cached={res['cached_tokens']} "
                f"cold={res['cold_tokens']} elapsed={res['elapsed_s']:.3f}s "
                f"rate={res['prefill_tok_s']:.1f} tok/s",
                flush=True,
            )
        if args.interval_s <= 0.0:
            break
        time.sleep(args.interval_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
