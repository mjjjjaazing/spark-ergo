"""Configuration loading and schema validation for spark-ergo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLUSTER_CONFIG = REPO_ROOT / "config" / "cluster.json"
DEFAULT_UPSTREAMS_LOCK = REPO_ROOT / "upstreams.lock.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_cluster_config(path: Path = DEFAULT_CLUSTER_CONFIG) -> dict[str, Any]:
    return load_json(path)


def load_upstreams_lock(path: Path = DEFAULT_UPSTREAMS_LOCK) -> dict[str, Any]:
    return load_json(path)


def validate_cluster_config(cfg: dict[str, Any]) -> list[str]:
    """Return a list of validation errors (empty list means valid)."""
    errors: list[str] = []
    required_top = ("architecture", "dspark_architecture", "models", "drafters", "host", "profiles")
    for key in required_top:
        if key not in cfg:
            errors.append(f"Missing top-level key: {key}")

    if errors:
        return errors

    arch = cfg["architecture"]
    kv_heads = arch.get("num_key_value_heads", 0)
    models = cfg["models"]
    drafters = cfg["drafters"]
    default_profile = cfg.get("default_profile")
    if default_profile not in cfg["profiles"]:
        errors.append(f"default_profile '{default_profile}' not found in profiles")

    for name, prof in cfg["profiles"].items():
        tp = prof.get("tp_size", 0)
        if tp <= 0:
            errors.append(f"Profile '{name}': invalid tp_size {tp}")
        elif kv_heads % tp != 0:
            errors.append(
                f"Profile '{name}': num_key_value_heads ({kv_heads}) not divisible by tp_size ({tp})"
            )
        if prof.get("model") not in models:
            errors.append(f"Profile '{name}': unknown model '{prof.get('model')}'")
        if prof.get("drafter") not in drafters:
            errors.append(f"Profile '{name}': unknown drafter '{prof.get('drafter')}'")
        if "dspark_draft_topk" in prof:
            topk = prof["dspark_draft_topk"]
            if type(topk) is not int or topk < 1:
                errors.append(f"Profile '{name}': dspark_draft_topk must be a positive integer")
        if "dspark_kv_cache_dtype" in prof:
            dkv = prof["dspark_kv_cache_dtype"]
            if dkv not in ("bfloat16", "fp8", "fp8_e4m3", "fp8_per_token_head", "int8_per_token_head", "auto"):
                errors.append(
                    f"Profile '{name}': dspark_kv_cache_dtype must be one of "
                    "('bfloat16', 'fp8', 'fp8_e4m3', 'fp8_per_token_head', 'int8_per_token_head', 'auto')"
                )
        if "draft_kv_pool" in prof:
            if type(prof["draft_kv_pool"]) is not bool:
                errors.append(f"Profile '{name}': draft_kv_pool must be a boolean")
            elif prof["draft_kv_pool"] and prof.get("disable_hybrid_kv_cache_manager"):
                errors.append(
                    f"Profile '{name}': draft_kv_pool requires hybrid KV cache manager "
                    "(cannot combine with disable_hybrid_kv_cache_manager=true)"
                )
        if prof.get("draft_kv_pool_cache_fraction") is not None:
            frac_d = prof["draft_kv_pool_cache_fraction"]
            if isinstance(frac_d, bool) or not isinstance(frac_d, (int, float)) or frac_d < 0.0:
                errors.append(
                    f"Profile '{name}': draft_kv_pool_cache_fraction must be a non-negative number"
                )
        if prof.get("prefix_cache_retention_interval") is not None:
            ret_iv = prof["prefix_cache_retention_interval"]
            if type(ret_iv) is not int or ret_iv < 0:
                errors.append(
                    f"Profile '{name}': prefix_cache_retention_interval must be a non-negative integer"
                )
        stream = prof.get("expert_streaming", {})
        frac = stream.get("resident_expert_fraction", 1.0)
        if not (0.0 < frac <= 1.0):
            errors.append(f"Profile '{name}': resident_expert_fraction must be in (0, 1], got {frac}")
        if not stream.get("enabled", False) and frac != 1.0:
            errors.append(
                f"Profile '{name}': expert_streaming disabled but resident_expert_fraction={frac}"
            )
        if "kv_transfer_config" in prof:
            from spark_ergo.render import kv_transfer_config_json

            try:
                kv_transfer_config_json(prof["kv_transfer_config"])
            except ValueError as exc:
                errors.append(f"Profile '{name}': {exc}")

    return errors
