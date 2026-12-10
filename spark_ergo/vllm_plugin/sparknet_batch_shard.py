"""Switchless-ring4 `all_to_all_vocab_shards` for `--enable-batch-sharded-sampling` via sparknet.

vLLM's `all_to_all_vocab_shards` uses PyNCCL P2P `all_to_all_single`, which opens QPs between
diagonal ring4 peers (r0<->r2, r1<->r3) that have no physical link and fails with
`ibv_modify_qp ... 110 Connection timed out`. sparknet's `RoceOneshotAllReduce.exchange` already
forwards peer chunks around the ring, so this module routes the exchange through it.

Rows are padded to `max(send_splits)` per peer (`[tp, max_rows, W]`); equal splits view the
input with zero copies. Stages of at most `_slot_bytes // (tp * row_bytes)` rows keep every
launch eligible under CUDA graph capture (dspark speculator); eager calls take one
`exchange()`, which pipelines stages itself.

Opt-in via `SPARK_ERGO_SPARKNET_BATCH_SHARD_A2A=1`; ineligible inputs use vLLM's original.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("vllm.spark_ergo.sparknet_batch_shard")

FLAG = "SPARK_ERGO_SPARKNET_BATCH_SHARD_A2A"
PACK_BYTES = 16  # sparknet exchange alignment.
PATCH_MODULES = (
    "vllm.v1.worker.gpu.sample.batch_shard",
    "vllm.v1.worker.gpu.model_runner",
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator",
)
_FN = "all_to_all_vocab_shards"
_warned = False


def _sparknet_runtime(tp_group):
    comm = getattr(getattr(tp_group, "device_communicator", None), "_sparknet_roce_comm", None)
    if comm is None or getattr(comm, "disabled", True):
        return None
    return getattr(comm, "_runtime", None)


def _fallback(orig_fn, reason, logits_shard, send_splits, num_local_rows):
    global _warned
    if not _warned:
        _warned = True
        logger.warning("spark-ergo: %s=1 falling back to PyNCCL all_to_all (%s)", FLAG, reason)
    if orig_fn is None:
        raise RuntimeError(f"sparknet all_to_all_vocab_shards ineligible ({reason}) and no fallback")
    return orig_fn(logits_shard, send_splits, num_local_rows)


def sparknet_all_to_all_vocab_shards(
    logits_shard, send_splits, num_local_rows, *, orig_fn=None, tp_group=None
):
    """Same contract as vLLM's `all_to_all_vocab_shards`: `send_splits[r]` rows go to rank r;
    returns `[num_local_rows, tp_size * shard_width]` full-vocab logits of this rank's rows."""
    if tp_group is None:
        from vllm.distributed.parallel_state import get_tp_group

        tp_group = get_tp_group()
    args = (logits_shard, send_splits, num_local_rows)
    rt = _sparknet_runtime(tp_group)
    if rt is None:
        return _fallback(orig_fn, "no live sparknet runtime", *args)
    tp = int(getattr(tp_group, "world_size", 0))
    splits = [int(s) for s in send_splits]
    if not logits_shard.is_cuda or logits_shard.dim() != 2 or len(splits) != tp:
        return _fallback(orig_fn, "not a 2-D CUDA tensor with tp_size splits", *args)
    rows, width = logits_shard.shape
    max_rows = max(splits)
    row_bytes = width * logits_shard.element_size()
    slot_bytes = int(getattr(rt, "_slot_bytes", 0))
    if (
        row_bytes % PACK_BYTES
        or not 0 < tp * row_bytes <= slot_bytes
        or sum(splits) != rows
        or min(splits) < 0
        or not 0 <= num_local_rows <= max_rows
    ):
        return _fallback(orig_fn, f"row_bytes={row_bytes} slot={slot_bytes} splits={splits}", *args)
    if max_rows == 0:
        return logits_shard.new_empty((0, tp * width))

    if (
        all(s == max_rows for s in splits)
        and logits_shard.is_contiguous()
        and logits_shard.data_ptr() % PACK_BYTES == 0
    ):
        send = logits_shard.view(tp, max_rows, width)  # Zero copy.
    else:
        # Padding rows stay uninitialized: receiver r reads only [:send_splits[r]] of each peer.
        send = logits_shard.new_empty((tp, max_rows, width))
        off = 0
        for p, s in enumerate(splits):
            if s:
                send[p, :s].copy_(logits_shard[off : off + s])
            off += s
    recv = logits_shard.new_empty((tp, max_rows, width))

    import torch

    if not torch.cuda.is_current_stream_capturing() and rt.should_exchange(send, recv):
        rt.exchange(send, recv, copy_self=True)
    else:
        # Per-peer slices [p, r0:r1] stay contiguous with 16-byte strides; no staging copy.
        stage = max(1, slot_bytes // (tp * row_bytes))
        for r0 in range(0, max_rows, stage):
            r1 = min(r0 + stage, max_rows)
            rt.exchange(send[:, r0:r1], recv[:, r0:r1], copy_self=True)
    return recv[:, :num_local_rows].permute(1, 0, 2).reshape(num_local_rows, tp * width)


def install_sparknet_batch_shard_patch() -> list[str]:
    """Replace `all_to_all_vocab_shards` in every vLLM module that binds it. Idempotent.

    Returns the module names now carrying the sparknet version.
    """
    import importlib

    try:
        base = importlib.import_module(PATCH_MODULES[0])
    except Exception:
        return []
    current = getattr(base, _FN, None)
    if current is None:
        return []
    wrapper = current if getattr(current, "_spark_ergo_sparknet_a2a", False) else None
    if wrapper is None:
        orig = current

        def wrapper(logits_shard, send_splits, num_local_rows):
            return sparknet_all_to_all_vocab_shards(
                logits_shard, send_splits, num_local_rows, orig_fn=orig
            )

        wrapper._spark_ergo_sparknet_a2a = True  # type: ignore[attr-defined]
        wrapper._spark_ergo_orig = orig  # type: ignore[attr-defined]
    patched = []
    for name in PATCH_MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, _FN):
            setattr(mod, _FN, wrapper)
            patched.append(name)
    print(f"[spark-ergo] {FLAG}=1: sparknet ring4 {_FN} in {', '.join(patched)}", flush=True)
    return patched

