"""Quality, tool-calling, determinism, and token-level KL-divergence gate for spark-ergo."""

from __future__ import annotations

import json
import math
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from spark_ergo.config import REPO_ROOT, load_json

DEFAULT_QUALITY_SUITE = REPO_ROOT / "config" / "suites" / "ergo-quality-gate.json"
DEFAULT_LOGPROB_FLOOR = -20.0


def _softmax_from_top_logprobs(top_lp: dict[str, float]) -> dict[str, float]:
    """Convert top-k token logprobs to a normalized probability distribution."""
    if not top_lp:
        return {}
    max_lp = max(top_lp.values())
    exps = {tok: math.exp(lp - max_lp) for tok, lp in top_lp.items()}
    total = sum(exps.values())
    if total <= 0.0:
        return {}
    return {tok: val / total for tok, val in exps.items()}


def compute_token_kl_and_agreement(
    ref_steps: list[dict[str, float]],
    cand_steps: list[dict[str, float]],
    logprob_floor: float = DEFAULT_LOGPROB_FLOOR,
) -> dict[str, float]:
    """Compute mean forward KL D_KL(P_ref || Q_cand) and top-1 agreement across aligned steps.

    Each step maps token string -> logprob (from OpenAI `top_logprobs`). Tokens present in
    reference top-k but absent from candidate top-k receive a smoothed floor logprob so KL
    remains finite and sensitive to tail drops.
    """
    n = min(len(ref_steps), len(cand_steps))
    if n == 0:
        return {"aligned_tokens": 0, "mean_kl": 0.0, "max_kl": 0.0, "top1_agreement": 0.0}

    kls: list[float] = []
    top1_hits = 0

    for idx in range(n):
        ref_lp = ref_steps[idx]
        cand_lp = cand_steps[idx]
        if not ref_lp or not cand_lp:
            continue

        ref_top1 = max(ref_lp.items(), key=lambda kv: kv[1])[0]
        cand_top1 = max(cand_lp.items(), key=lambda kv: kv[1])[0]
        if ref_top1 == cand_top1:
            top1_hits += 1

        p_ref = _softmax_from_top_logprobs(ref_lp)
        # Align candidate support to union of ref + cand keys with floor smoothing
        union_cand_lp = dict(cand_lp)
        for tok in ref_lp:
            if tok not in union_cand_lp:
                union_cand_lp[tok] = logprob_floor
        q_cand = _softmax_from_top_logprobs(union_cand_lp)

        kl = 0.0
        for tok, p in p_ref.items():
            if p <= 0.0:
                continue
            q = max(q_cand.get(tok, 1e-12), 1e-12)
            kl += p * math.log(p / q)
        kls.append(max(0.0, kl))

    if not kls:
        return {"aligned_tokens": 0, "mean_kl": 0.0, "max_kl": 0.0, "top1_agreement": 0.0}

    return {
        "aligned_tokens": len(kls),
        "mean_kl": sum(kls) / len(kls),
        "max_kl": max(kls),
        "top1_agreement": top1_hits / len(kls),
    }


def extract_top_logprobs(choice: dict[str, Any]) -> list[dict[str, float]]:
    """Extract per-step {token: logprob} dicts from an OpenAI chat completion choice."""
    lp_obj = choice.get("logprobs") or {}
    content = lp_obj.get("content") or []
    steps: list[dict[str, float]] = []
    for item in content:
        top_list = item.get("top_logprobs") or []
        step_map: dict[str, float] = {}
        for entry in top_list:
            tok = entry.get("token")
            lp = entry.get("logprob")
            if isinstance(tok, str) and isinstance(lp, (int, float)):
                step_map[tok] = float(lp)
        if not step_map and isinstance(item.get("token"), str) and isinstance(item.get("logprob"), (int, float)):
            step_map[item["token"]] = float(item["logprob"])
        if step_map:
            steps.append(step_map)
    return steps


def evaluate_case_response(case: dict[str, Any], message: dict[str, Any]) -> tuple[bool, str]:
    """Validate a single chat completion message against the case's acceptance criteria."""
    content = message.get("content") or ""

    if "expected_tool_call" in case:
        exp = case["expected_tool_call"]
        calls = message.get("tool_calls") or []
        if not calls:
            return False, "no tool_calls returned"
        fn = calls[0].get("function") or {}
        if fn.get("name") != exp["name"]:
            return False, f"expected tool {exp['name']}, got {fn.get('name')}"
        raw_args = fn.get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON tool arguments: {exc}"
        for k, v in exp.get("required_args", {}).items():
            if parsed_args.get(k) != v:
                return False, f"tool arg '{k}': expected {v!r}, got {parsed_args.get(k)!r}"
        return True, "tool call exact match"

    if "expected_json" in case:
        cleaned = content.strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON output: {exc}"
        if parsed != case["expected_json"]:
            return False, f"JSON mismatch: expected {case['expected_json']}, got {parsed}"
        return True, "strict JSON match"

    if "expected_regex" in case:
        if not re.search(case["expected_regex"], content):
            return False, f"regex {case['expected_regex']!r} not matched"
        return True, "regex match"

    if "must_contain" in case:
        missing = [sub for sub in case["must_contain"] if sub not in content]
        if missing:
            return False, f"missing substrings: {missing}"
        return True, "substrings present"

    return True, "no explicit assertion"


def _post_chat_completion(
    base_url: str,
    model: str,
    case: dict[str, Any],
    top_logprobs: int = 10,
    api_key: str = "EMPTY",
    timeout_s: int = 300,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": case["messages"],
        "temperature": case.get("temperature", 0.0),
        "max_tokens": case.get("max_tokens", 256),
        "seed": 42,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }
    if "tools" in case:
        payload["tools"] = case["tools"]
        payload["tool_choice"] = "auto"

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _canonical_tool_calls(calls: Any) -> list[tuple[Any, Any, Any]]:
    """Strip ephemeral server-generated tool call IDs before determinism checks."""
    if not calls:
        return []
    out: list[tuple[Any, Any, Any]] = []
    for call in calls:
        fn = call.get("function") or {}
        out.append((call.get("type"), fn.get("name"), fn.get("arguments")))
    return out


def run_quality_gate(
    base_url: str,
    model: str,
    suite_path: Path = DEFAULT_QUALITY_SUITE,
    reference_path: Path | None = None,
    check_determinism: bool = True,
    top_logprobs: int = 10,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    """Execute the full quality, tool-calling, determinism, and optional KL gate."""
    suite = load_json(suite_path)
    ref_by_id: dict[str, Any] = {}
    if reference_path is not None:
        ref_doc = load_json(reference_path)
        for item in ref_doc.get("results", []):
            ref_by_id[item["id"]] = item

    results: list[dict[str, Any]] = []
    det_diffs = 0
    tool_total = 0
    tool_pass = 0
    reasoning_total = 0
    reasoning_pass = 0
    all_kl_weighted_sum = 0.0
    all_top1_hits = 0.0
    all_aligned = 0

    for case in suite["cases"]:
        resp1 = _post_chat_completion(base_url, model, case, top_logprobs=top_logprobs, api_key=api_key)
        choice1 = resp1["choices"][0]
        msg1 = choice1["message"]
        passed, detail = evaluate_case_response(case, msg1)
        steps1 = extract_top_logprobs(choice1)

        deterministic = True
        if check_determinism:
            resp2 = _post_chat_completion(base_url, model, case, top_logprobs=top_logprobs, api_key=api_key)
            msg2 = resp2["choices"][0]["message"]
            if (msg1.get("content") != msg2.get("content")) or (
                _canonical_tool_calls(msg1.get("tool_calls"))
                != _canonical_tool_calls(msg2.get("tool_calls"))
            ):
                deterministic = False
                det_diffs += 1

        if case["domain"] == "tool_calling":
            tool_total += 1
            if passed:
                tool_pass += 1
        elif case["domain"] in ("reasoning", "coding"):
            reasoning_total += 1
            if passed:
                reasoning_pass += 1

        kl_stats: dict[str, float] | None = None
        if case["id"] in ref_by_id:
            kl_stats = compute_token_kl_and_agreement(ref_by_id[case["id"]].get("top_logprobs", []), steps1)
            aligned = int(kl_stats["aligned_tokens"])
            all_aligned += aligned
            all_kl_weighted_sum += kl_stats["mean_kl"] * aligned
            all_top1_hits += kl_stats["top1_agreement"] * aligned

        results.append(
            {
                "id": case["id"],
                "domain": case["domain"],
                "passed": passed,
                "detail": detail,
                "deterministic": deterministic,
                "message": msg1,
                "top_logprobs": steps1,
                "kl_vs_reference": kl_stats,
            }
        )

    thresholds = suite["thresholds"]
    tool_rate = (tool_pass / tool_total) if tool_total else 1.0
    reasoning_rate = (reasoning_pass / reasoning_total) if reasoning_total else 1.0
    mean_kl = (all_kl_weighted_sum / all_aligned) if all_aligned > 0 else None
    top1_agree = (all_top1_hits / all_aligned) if all_aligned > 0 else None

    gate_passed = (
        all(r["passed"] for r in results)
        and tool_rate >= thresholds["min_tool_pass_rate"]
        and reasoning_rate >= thresholds["min_reasoning_pass_rate"]
        and (det_diffs == 0 if thresholds["require_zero_determinism_diffs"] else True)
        and (mean_kl is None or mean_kl <= thresholds["max_mean_kl"])
        and (top1_agree is None or top1_agree >= thresholds["min_top1_agreement"])
    )

    return {
        "schema_version": 1,
        "suite_name": suite["suite_name"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "model": model,
        "reference": str(reference_path) if reference_path else None,
        "summary": {
            "gate_passed": gate_passed,
            "cases_passed": sum(1 for r in results if r["passed"]),
            "cases_total": len(results),
            "tool_pass_rate": tool_rate,
            "reasoning_pass_rate": reasoning_rate,
            "determinism_diffs": det_diffs,
            "aligned_kl_tokens": all_aligned,
            "mean_kl": mean_kl,
            "top1_agreement": top1_agree,
        },
        "results": results,
    }
