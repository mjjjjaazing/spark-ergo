"""Deterministic Docker and serving command renderer for spark-ergo."""

from __future__ import annotations

import json
import shlex
from typing import Any

EXL3_308_PROFILE = "tp4-ring-exl3-308"
EXL3_MIA_PROFILE = "tp4-ring-exl3-250"
EXL3_RING_PROFILES = (EXL3_308_PROFILE, EXL3_MIA_PROFILE)
KV_ROLES = ("kv_producer", "kv_consumer", "kv_both")


def kv_transfer_config_json(ktc: Any) -> str:
    """Validate a profile's kv_transfer_config and return deterministic compact JSON."""
    if not isinstance(ktc, dict):
        raise ValueError(f"kv_transfer_config must be an object, got {type(ktc).__name__}")
    if not isinstance(ktc.get("kv_connector"), str) or not ktc["kv_connector"]:
        raise ValueError("kv_transfer_config.kv_connector must be a non-empty string")
    if ktc.get("kv_role") not in KV_ROLES:
        raise ValueError(f"kv_transfer_config.kv_role must be one of {KV_ROLES}, got {ktc.get('kv_role')!r}")
    if not isinstance(ktc.get("kv_connector_extra_config", {}), dict):
        raise ValueError("kv_transfer_config.kv_connector_extra_config must be an object")
    return json.dumps(ktc, sort_keys=True, separators=(",", ":"))


def build_vllm_serve_args(
    cfg: dict[str, Any],
    profile_name: str,
    model_path: str,
    drafter_path: str,
    *,
    rank: int = 0,
    head_ip: str | None = None,
) -> list[str]:
    """Build exact vllm serve CLI args for Amazon-FMR/Ergo (+ optional Ergo-dspark)."""
    prof = cfg["profiles"][profile_name]
    is_exl3 = prof.get("engine") == "vllm-tilelang-exl3"
    # Prefix caching defaults off on EXL3 ring profiles unless explicitly enabled in profile config.
    enable_prefix_caching = prof.get("enable_prefix_caching", profile_name not in EXL3_RING_PROFILES)
    prefix_cache_arg = "--enable-prefix-caching" if enable_prefix_caching else "--no-enable-prefix-caching"
    spec_cfg: dict[str, Any] = {
        "method": "dspark",
        "model": drafter_path,
        "num_speculative_tokens": (
            int(prof.get("num_speculative_tokens", 4))
            if is_exl3 else int(cfg["dspark_architecture"]["block_size"])
        ),
        "attention_backend": "TRITON_ATTN" if is_exl3 else "FLASH_ATTN",
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block",
    }
    if is_exl3:
        spec_cfg["kv_cache_dtype"] = str(prof.get("dspark_kv_cache_dtype", "bfloat16"))
    if "dspark_draft_topk" in prof:
        spec_cfg["dspark_draft_topk"] = prof["dspark_draft_topk"]
    if prof.get("enable_adaptive_verification"):
        spec_cfg["enable_adaptive_verification"] = True
    args: list[str] = [] if is_exl3 else ["vllm", "serve"]
    args.extend(
        [
            model_path,
            "--served-model-name",
            f"amazon-ergo-{profile_name}",
            "--tensor-parallel-size",
            str(prof["tp_size"]),
        ]
    )
    if not is_exl3:
        args.append("--enable-expert-parallel")
    if head_ip is not None:
        args.extend(
            [
                "--distributed-executor-backend",
                "mp",
                "--nnodes",
                str(prof["tp_size"]),
                "--node-rank",
                str(rank),
                "--master-addr",
                head_ip,
                "--master-port",
                "29500",
            ]
        )
    args.extend(
        [
            "--max-model-len",
            str(prof["max_model_len"]),
            "--max-num-seqs",
            str(prof["max_num_seqs"]),
            "--kv-cache-dtype",
            str(prof["kv_cache_dtype"]),
            "--override-generation-config",
            # Server defaults only: explicit request sampling fields still win.
            json.dumps(
                {"max_new_tokens": 131072, **prof.get("override_generation_config", {})},
                separators=(",", ":"),
            ),
            prefix_cache_arg,
            "--async-scheduling",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "ergo",
            "--tool-strict-level",
            "function",
            "--reasoning-parser",
            "ergo",
        ]
    )
    if "kv_cache_memory_bytes" in prof:
        args.extend(["--kv-cache-memory-bytes", str(prof["kv_cache_memory_bytes"])])
    # KV offload spill dirs live under the always-mounted /cache volume, so they survive restarts.
    if "kv_transfer_config" in prof:
        args.extend(["--kv-transfer-config", kv_transfer_config_json(prof["kv_transfer_config"])])
    if is_exl3:
        args.extend(
            [
                "--max-num-batched-tokens",
                str(prof.get("max_num_batched_tokens", 1024)),
                "--gpu-memory-utilization",
                "0.85",
                "--no-enable-flashinfer-autotune",
                "--attention-config",
                json.dumps({"backend": "TRITON_ATTN"}, separators=(",", ":")),
                "--speculative-config",
                json.dumps(spec_cfg, separators=(",", ":")),
                "--compilation-config",
                json.dumps(
                    {
                        "mode": 0,
                        "cudagraph_mode": "FULL_DECODE_ONLY",
                        "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8],
                    },
                    separators=(",", ":"),
                ),
            ]
        )
        if prof.get("draft_kv_pool"):
            args.append("--draft-kv-pool")
    else:
        args.extend(
            [
                "--speculative-config",
                json.dumps(spec_cfg, separators=(",", ":")),
            ]
        )
        if prof.get("draft_kv_pool", True):
            args.append("--draft-kv-pool")
    if prof.get("draft_kv_pool_cache_fraction") is not None:
        args.extend(["--draft-kv-pool-cache-fraction", str(prof["draft_kv_pool_cache_fraction"])])
    if prof.get("prefix_cache_retention_interval") is not None:
        args.extend(["--prefix-cache-retention-interval", str(prof["prefix_cache_retention_interval"])])
    if rank == 0:
        args.extend(["--host", "0.0.0.0", "--port", "8000"])
    else:
        args.append("--headless")
    stream = prof.get("expert_streaming", {})
    load_format = prof.get("load_format")
    if load_format is None and not stream.get("enabled", False) and stream.get("loader") == "direct":
        load_format = "direct"
    if load_format is not None:
        args.extend(["--load-format", str(load_format)])
    if prof.get("disable_hybrid_kv_cache_manager"):
        args.append("--disable-hybrid-kv-cache-manager")
    if prof.get("enable_batch_sharded_sampling"):
        args.append("--enable-batch-sharded-sampling")
    if prof.get("performance_mode"):
        args.extend(["--performance-mode", str(prof["performance_mode"])])
    return args


def build_tensorfold_args(cfg: dict[str, Any], profile_name: str, model_path: str, drafter_path: str) -> list[str]:
    """Build TensorFold native server launch args for backend comparison."""
    prof = cfg["profiles"][profile_name]
    return [
        "tensorfold-server",
        "--model",
        model_path,
        "--draft-model",
        drafter_path,
        "--tp-size",
        str(prof["tp_size"]),
        "--max-context",
        str(prof["max_model_len"]),
        "--max-seqs",
        str(prof["max_num_seqs"]),
        "--kv-dtype",
        str(prof["kv_cache_dtype"]),
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]


def build_dgpp_args(cfg: dict[str, Any], profile_name: str, model_path: str, drafter_path: str) -> list[str]:
    """Build native dgpp-cluster launch args for HawkBearPig/dgpp v0.3.3 on 4x DGX Sparks."""
    prof = cfg["profiles"][profile_name]
    return [
        "python3",
        "scripts/dgpp-cluster",
        "up",
        "--config",
        f"deploy/cluster_ergo_{profile_name}.json",
        "--model",
        model_path,
        "--dflash-model",
        drafter_path,
        "--kv-capacity",
        str(prof["max_model_len"]),
    ]


def render_rank_command(
    cfg: dict[str, Any],
    nodes_cfg: dict[str, Any],
    profile_name: str,
    rank: int,
    image: str | None = None,
    hf_cache_host_dir: str = "$HOME/.cache/huggingface",
    cache_host_dir: str = "$HOME/spark-ergo-cache",
) -> dict[str, Any]:
    """Render deterministic docker run command and env for a single rank."""
    prof = cfg["profiles"][profile_name]
    host = cfg["host"]
    model = cfg["models"][prof["model"]]
    drafter = cfg["drafters"][prof["drafter"]]

    nodes = nodes_cfg["nodes"]
    matching = [n for n in nodes if int(n["rank"]) == rank]
    if not matching:
        raise ValueError(f"Rank {rank} not found in nodes config")
    node = matching[0]
    heads = [n for n in nodes if n.get("head")]
    if not heads:
        raise ValueError("No head node marked in nodes config")
    head_ip = heads[0]["management_ip"]

    engine = prof["engine"]
    if image:
        resolved_image = image
    elif engine == "tensorfold-native":
        resolved_image = "spark-ergo-tensorfold:dev"
    elif engine == "vllm-tilelang-exl3":
        resolved_image = "spark-ergo-exl3:dev"
    else:
        resolved_image = "spark-ergo:dev"

    env: dict[str, str] = dict(host["environment"])
    env.update(prof.get("environment", {}))
    mgmt_if = node.get("management_ifname") or nodes_cfg.get("management_ifname")
    if mgmt_if and any(
        k in env for k in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME")
    ):
        clean_if = str(mgmt_if).lstrip("=")
        if "GLOO_SOCKET_IFNAME" in env:
            env["GLOO_SOCKET_IFNAME"] = clean_if
        if "NCCL_SOCKET_IFNAME" in env:
            env["NCCL_SOCKET_IFNAME"] = f"={clean_if}"
        if "TP_SOCKET_IFNAME" in env:
            env["TP_SOCKET_IFNAME"] = clean_if
    env.setdefault("VLLM_USE_RUST_FRONTEND", "1")
    env["VLLM_HOST_IP"] = str(node["management_ip"])
    env["SPARK_ERGO_PROFILE"] = profile_name
    env["SPARK_ERGO_RANK"] = str(rank)
    env["SPARK_ERGO_WORLD_SIZE"] = str(prof["tp_size"])
    env["MASTER_ADDR"] = head_ip
    env["MASTER_PORT"] = "29500"
    env["SPARKNET_TRANSPORT"] = prof["transport"]
    if prof["transport"] == "oneshot-ring4":
        subnets = node.get("roce_subnets")
        env.update(
            SPARK_ERGO_SPARKNET="1",
            TILELANG_CACHE_DIR="/cache/tilelang",
            SPARKNET_ROCE_TOPOLOGY=nodes_cfg["topology"],
            SPARKNET_ROCE_PEER_HCAS=json.dumps(
                node["roce_peer_hcas"], sort_keys=True, separators=(",", ":")
            ),
            SPARKNET_ROCE_SUBNETS=(
                json.dumps(subnets, sort_keys=True, separators=(",", ":"))
                if subnets
                else ""
            ),
            SPARKNET_ROCE_PROXY_CPU="fast",
        )
        env.setdefault("SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES", "2097152")
        env.setdefault(
            "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES",
            "2097152" if engine == "vllm-tilelang-exl3" else "1048576",
        )
        env.setdefault("SPARKNET_ROCE_ALLGATHER_MAX_BYTES", "2097152")
        env.setdefault("SPARKNET_ROCE_TIMEOUT_MS", "10000")
    if engine == "vllm-tilelang-exl3":
        env["OMP_NUM_THREADS"] = "1"
        env["SPARK_ERGO_FAST_LOADER"] = "1"
        env["SPARK_ERGO_EMBED_BF16"] = "1"
        env["SPARK_ERGO_EXL3_MGEMM_MAX_SLOTS"] = "1024"
        env.setdefault(
            "SPARK_ERGO_TP_MOE_CHUNK_TOKENS",
            str(prof.get("max_num_batched_tokens", 1024)),
        )
        # A profile opts in after qualifying the fused path on its serving stack.
        env.setdefault("SPARK_ERGO_TP_MOE_FUSED_MAX_TOKENS", "0")
    if profile_name in EXL3_RING_PROFILES:
        env.setdefault("SPARK_ERGO_EXL3_MAX_AUTOTUNE_ROWS", "0")
    if profile_name == EXL3_308_PROFILE:
        env.setdefault("SPARK_ERGO_TP_MOE_COOP", "1")
        env.setdefault("SPARK_ERGO_TRITON_EXPERT_NORM", "1")
        # The qualification image also accepts the experimental collective flag.
        env["SPARK_ERGO_TP_MOE_REDUCE_SCATTER"] = "0"
    if "fp8_dense" in prof:
        env["SPARK_ERGO_FP8_DENSE"] = "1" if prof["fp8_dense"] else "0"
    stream = prof.get("expert_streaming", {})
    if stream.get("enabled"):
        env["SPARK_ERGO_EXPERT_STREAMING"] = "1"
        env["SPARK_ERGO_RESIDENT_EXPERT_FRACTION"] = str(stream["resident_expert_fraction"])
        env["SPARK_ERGO_EXPERT_LOADER"] = str(stream["loader"])

    docker_run_args = host["docker_run_args"]
    if not prof.get("pin_container_cpus", True):
        docker_run_args = [arg for arg in docker_run_args if not arg.startswith("--cpuset-cpus=")]
    docker_cmd: list[str] = [
        "docker",
        "run",
        "-d",
        "--name",
        f"spark-ergo-r{rank}",
        "--restart",
        "unless-stopped",
        *docker_run_args,
        "-v",
        f"{hf_cache_host_dir}:/root/.cache/huggingface:rw",
        "-v",
        f"{cache_host_dir}:/cache:rw",
    ]
    model_ref = model["repo"]
    drafter_ref = drafter["repo"]
    if "local_model_shards" in prof:
        docker_cmd.extend(["-v", f"{prof['local_model_shards']}/rank-{rank}:/model:ro"])
        model_ref = "/model"
    if "local_drafter" in prof:
        docker_cmd.extend(["-v", f"{prof['local_drafter']}:/dspark:ro"])
        drafter_ref = "/dspark"

    for k in sorted(env):
        docker_cmd.extend(["-e", f"{k}={env[k]}"])

    docker_cmd.append(resolved_image)

    if engine == "dgpp-native":
        inner_cmd = build_dgpp_args(cfg, profile_name, model_ref, drafter_ref)
        full_cmd = inner_cmd
    elif engine == "tensorfold-native":
        inner_cmd = build_tensorfold_args(cfg, profile_name, model_ref, drafter_ref)
        full_cmd = docker_cmd + inner_cmd
    else:
        inner_cmd = build_vllm_serve_args(
            cfg,
            profile_name,
            model_ref,
            drafter_ref,
            rank=rank,
            head_ip=head_ip,
        )
        full_cmd = docker_cmd + inner_cmd
    return {
        "node": node["name"],
        "rank": rank,
        "management_ip": node["management_ip"],
        "head": bool(node.get("head", False)),
        "profile": profile_name,
        "engine": engine,
        "image": resolved_image,
        "argv": full_cmd,
        "shell": " ".join(
            '"$HOME"/' + shlex.quote(tok.removeprefix("$HOME/"))
            if tok.startswith("$HOME/") else shlex.quote(tok)
            for tok in full_cmd
        ),
    }


def render_cluster_plan(
    cfg: dict[str, Any],
    nodes_cfg: dict[str, Any],
    profile_name: str,
    image: str | None = None,
) -> list[dict[str, Any]]:
    prof = cfg["profiles"][profile_name]
    tp = int(prof["tp_size"])
    return [render_rank_command(cfg, nodes_cfg, profile_name, rank=r, image=image) for r in range(tp)]
