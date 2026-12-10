"""Exact distributed local top-k for `DSparkSpeculator._sample_sequential_topk` on TP>=2.

Stock vLLM AllGathers the full `[M, V]` draft logits, casts them to FP32, runs
`topk(k)` over all `V` columns and fills `[M, V]` with `-inf`. On Ergo (TP4,
V=262144, k=4096) that is a 7 MiB/rank gather at c=8 plus ~2 ms of compute.

With `SPARK_ERGO_DSPARK_DIST_TOPK=1` each rank instead:

1. computes its BF16/FP16 vocab shard (`compute_draft_logits_local`),
2. selects its local top-k,
3. packs `(raw 16-bit value, 16-bit local column)` into one int32 per candidate,
4. AllGathers `[M, k]` int32 (896 KiB at c=8 instead of 7 MiB of BF16),
5. merges the `tp * k` candidates with one more top-k.

Exactness: the global top-k is contained in the union of the shard top-k's.
Stock `topk` on GB10 is PyTorch's CUDA radix select. It ranks floats by their
radix key (so `-0.0 < +0.0`, and every NaN ranks first, all NaNs equal), and on
the k-th boundary it takes equal values lowest index first. The local stage is
that same `topk` on the BF16/FP16 shard (BF16 -> FP32 preserves the radix order).
The merge re-ranks the `tp * k` candidates by a unique int64 key, radix order
then lowest global id, which reproduces the rule over the full vocabulary. The
dense logit rows handed to `_sample_logits` are then bit-identical to stock (the
order of the k candidates never reaches them). Values cross the wire as raw bits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

try:
    import torch
except ImportError:  # CPU-only CI without torch: wiring still imports.
    torch = None  # type: ignore[assignment]

FLAG = "SPARK_ERGO_DSPARK_DIST_TOPK"
# Calibration/safety knob: "0" falls back to a per-step `torch.full(-inf)` like stock.
PERSIST_FLAG = "SPARK_ERGO_DSPARK_DIST_TOPK_PERSIST_NEG_INF"
MAX_SHARD_W = 1 << 16  # local column must fit in the low 16 bits
NEG_INF_BUF_MAX_BYTES = 256 << 20  # ponytail: larger -> per-step torch.full

_PLAN_ATTR = "_spark_ergo_dist_topk_plan"


def enabled(env: dict[str, str] | None = None) -> bool:
    return (os.environ if env is None else env).get(FLAG, "0") == "1"


def radix16(bits: "torch.Tensor", floats: "torch.Tensor") -> "torch.Tensor":
    """CUDA-topk order key in [-32768, 32767] for sign-extended BF16/FP16 `bits`.

    `floats` is the same data as BF16/FP16 (only its NaN mask is read). Non-negative
    floats keep their bits, negative floats reverse (`-0.0` just below `+0.0`), and
    every NaN becomes the maximum, as in `TopKTypeConfig<float>::convert`.
    """
    key = torch.where(bits < 0, -32769 - bits, bits)
    return key.masked_fill_(floats.isnan(), 32767)


def local_topk_packed(local_logits: "torch.Tensor", k: int, valid_cols: int) -> "torch.Tensor":
    """`[M, W]` BF16/FP16 shard -> `[M, k]` int32 `(raw bits << 16) | local column`.

    Columns `>= valid_cols` (vocab padding) become `-inf` in place: they lose every
    tie to real columns (higher ids) and are never in the global top-k when k <= vocab.
    """
    if valid_cols < local_logits.shape[-1]:
        local_logits[:, valid_cols:] = float("-inf")
    _, col = local_logits.topk(k, dim=-1, sorted=False)
    # Raw bits by column, not topk's values: a backend may canonicalize NaN payloads.
    bits = local_logits.view(torch.int16).gather(1, col).to(torch.int32)
    return torch.add(col.to(torch.int32), bits, alpha=1 << 16)


def merge_candidates(
    gathered: "torch.Tensor", k: int, rank_offsets: "torch.Tensor", dtype: "torch.dtype"
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """`[M, tp * k]` gathered packed candidates -> (values `[M, k]` in `dtype`, int64 ids).

    `rank_offsets` is `[1, tp, 1]` int64 holding `rank * shard_w`. Output is sorted in
    CUDA-topk order, lowest global id first among equal keys.
    """
    rows, width = gathered.shape
    tp = width // k
    bits = gathered >> 16  # arithmetic shift: sign-extended raw 16-bit value
    floats = bits.to(torch.int16).view(dtype)
    gid = ((gathered & 0xFFFF).view(rows, tp, k).to(torch.int64) + rank_offsets).view(rows, width)
    key = radix16(bits, floats).to(torch.int64) * (1 << 32) - gid  # unique: gid < 2**32
    _, pos = key.topk(k, dim=-1)
    # Gather the int bits, not `floats`: CPU gather canonicalizes BF16 NaN payloads.
    return bits.gather(1, pos).to(torch.int16).view(dtype), gid.gather(1, pos)


@dataclass
class _Plan:
    tp: int
    k: int
    shard_w: int
    valid_cols: int
    vocab: int
    out_dtype: Any
    rank_offsets: Any
    neg_inf_buf: Any  # [max_num_reqs, n_spec, vocab] all -inf between steps, or None


def _tp_info() -> tuple[int, int]:
    from vllm.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    return group.world_size, group.rank_in_group


def _all_gather(x: "torch.Tensor") -> "torch.Tensor":
    from vllm.distributed import tensor_model_parallel_all_gather

    return tensor_model_parallel_all_gather(x, dim=-1)


def _static_gate(spec: Any) -> tuple[int, int, int, int] | None:
    """Host-only checks: (tp, rank, k, vocab), or None for the stock path."""
    model = spec.model
    if not hasattr(model, "compute_draft_logits_local"):
        return None
    tp, rank = _tp_info()
    if tp < 2:
        return None
    lm_tp = getattr(getattr(model, "lm_head", None), "tp_size", tp)
    vocab = getattr(getattr(model, "logits_processor", None), "org_vocab_size", None)
    topk = getattr(spec, "_draft_topk", None)
    if lm_tp != tp or not isinstance(vocab, int) or topk is None:
        return None
    k = int(topk)
    if not 1 <= k <= vocab:
        return None
    return tp, rank, k, vocab


def _make_plan(spec: Any, local: "torch.Tensor", gate: tuple[int, int, int, int]) -> _Plan | None:
    tp, rank, k, vocab = gate
    shard_w = local.shape[-1]
    if (
        local.dtype not in (torch.bfloat16, torch.float16)
        or local.dim() != 2
        or shard_w > MAX_SHARD_W
        or k > shard_w
        or tp * shard_w < vocab
    ):
        return None
    out_dtype = getattr(spec.model, "_draft_fp8_logits_dtype", None) or local.dtype
    n_spec = spec.num_speculative_steps
    buf = None
    nbytes = spec.max_num_reqs * n_spec * vocab * torch.empty((), dtype=out_dtype).element_size()
    if os.environ.get(PERSIST_FLAG, "1") == "1" and nbytes <= NEG_INF_BUF_MAX_BYTES:
        buf = torch.full((spec.max_num_reqs, n_spec, vocab), float("-inf"),
                         dtype=out_dtype, device=local.device)
    offsets = (torch.arange(tp, dtype=torch.int64, device=local.device) * shard_w).view(1, tp, 1)
    valid = max(0, min(shard_w, vocab - rank * shard_w))
    return _Plan(tp, k, shard_w, valid, vocab, out_dtype, offsets, buf)


def _capturing() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def sample_sequential_topk_dist(spec: Any, orig: Any, num_reqs: int, head_hidden: "torch.Tensor") -> None:
    plan = getattr(spec, _PLAN_ATTR, None)
    if plan is False:
        return orig(spec, num_reqs, head_hidden)
    min_reqs = int(os.environ.get("SPARK_ERGO_DSPARK_DIST_TOPK_MIN_REQS", "1"))
    if plan is not None and num_reqs < min_reqs:
        return orig(spec, num_reqs, head_hidden)
    gate = None
    if plan is None:
        gate = _static_gate(spec)
        # Plans allocate; build them on an eager (warmup/profile) step, never mid-capture.
        if gate is None or _capturing():
            if gate is None:
                setattr(spec, _PLAN_ATTR, False)
            return orig(spec, num_reqs, head_hidden)

    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
    local = spec.model.compute_draft_logits_local(sample_hidden)
    if plan is None:
        plan = _make_plan(spec, local, gate)
        setattr(spec, _PLAN_ATTR, plan or False)
        if plan is None:
            return orig(spec, num_reqs, head_hidden)
        print(
            f"[spark-ergo] {FLAG}=1: distributed local top-k (tp={plan.tp}, k={plan.k}, "
            f"shard_w={plan.shard_w}, vocab={plan.vocab}, out={plan.out_dtype}, "
            f"persistent -inf buffer={'on' if plan.neg_inf_buf is not None else 'off'})",
            flush=True,
        )

    k = plan.k
    packed = local_topk_packed(local, k, plan.valid_cols)
    values, ids = merge_candidates(_all_gather(packed), k, plan.rank_offsets, local.dtype)
    base_values = values.to(plan.out_dtype).view(num_reqs, n_spec, k)
    draft_indices = ids.view(num_reqs, n_spec, k)
    if plan.neg_inf_buf is not None:
        base_logits = plan.neg_inf_buf[:num_reqs]
    else:
        base_logits = torch.full((num_reqs, n_spec, plan.vocab), float("-inf"),
                                 dtype=plan.out_dtype, device=local.device)
    try:
        _markov_tail(spec, num_reqs, sample_hidden, base_logits, base_values, draft_indices)
    finally:
        if plan.neg_inf_buf is not None:
            restore_neg_inf(base_logits, draft_indices)


def restore_neg_inf(base_logits: "torch.Tensor", draft_indices: "torch.Tensor") -> None:
    """Re-establish the all `-inf` invariant: the Markov loop writes only `draft_indices`."""
    base_logits.scatter_(2, draft_indices, float("-inf"))


def _markov_tail(
    self: Any,
    num_reqs: int,
    sample_hidden: "torch.Tensor",
    base_logits: "torch.Tensor",
    base_values: "torch.Tensor",
    draft_indices: "torch.Tensor",
) -> None:
    # Verbatim from the Ergo image's `DSparkSpeculator._sample_sequential_topk`
    # (vllm/v1/worker/gpu/spec_decode/dspark/speculator.py, after `fill_(-inf)`).
    n_spec = self.num_speculative_steps
    num_sample = num_reqs * n_spec
    idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
    sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
    confidence_markov_embeds = []
    prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
    hidden_by_step = sample_hidden.view(num_reqs, n_spec, -1)
    state = None

    for i in range(n_spec):
        markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
        if self.use_confidence_head:
            confidence_markov_embeds.append(markov_embed)
        logits_i = self.model.apply_markov_bias_gathered(
            markov_embed,
            base_logits[:, i],
            base_values[:, i],
            draft_indices[:, i],
        )
        draft_sampled_i = self._sample_logits(
            logits_i, idx_map[:, i], sample_pos[:, i], i
        )
        self.draft_tokens[:num_reqs, i] = draft_sampled_i
        prev = draft_sampled_i

    if self.use_confidence_head:
        confidence = self.model.compute_confidence(
            sample_hidden,
            torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
        )
        self.draft_token_confidence_probs[:num_reqs] = confidence.view(
            num_reqs, n_spec
        )


def install_dspark_dist_topk_patch(cls: Any = None) -> bool:
    """Patch `DSparkSpeculator._sample_sequential_topk`. Idempotent; True when installed."""
    if cls is None:
        try:
            from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator as cls
        except Exception:
            return False
    orig = getattr(cls, "_sample_sequential_topk", None)
    if orig is None:
        return False
    if getattr(orig, "_spark_ergo_dist_topk", False):
        return True

    def _sample_sequential_topk(self: Any, num_reqs: int, head_hidden: Any) -> None:
        return sample_sequential_topk_dist(self, orig, num_reqs, head_hidden)

    _sample_sequential_topk._spark_ergo_dist_topk = True  # type: ignore[attr-defined]
    _sample_sequential_topk._spark_ergo_orig = orig  # type: ignore[attr-defined]
    cls._sample_sequential_topk = _sample_sequential_topk
    return True
