"""Adaptive DSpark speculation depth K for Ergo on 4x GB10 (TP4 ring, EXL3 2.50 bpw).

Throughput model, B requests at depth K, verify T = B * (K + 1) tokens per step:

    E_u(T)  = E * (1 - ((E - top_k) / E) ** T)        unique routed experts per MoE layer
    step_ms = fixed_ms + B * ctx * ctx_ms_per_token   dense + shared + attention + RoCE + DSpark
            + routed_ms_k7 * E_u(T) / E_u(8)          routed-expert DRAM reads, B=1 K=7 anchor
            + per_token_ms * T                        compute term, uncalibrated (0 by default)
    tok/s   = B * (1 + sum(p[:K])) / step_ms * 1000

`p[i]` is vLLM's per-position acceptance: P(the first i+1 drafts are all accepted), so
`1 + sum(p[:K])` is the mean number of tokens one request emits per step.

E_u assumes uniform, independent routing (exact for uniform top-k without replacement
within a token). Real sigmoid top-8 routing is skewed and correlated across adjacent tokens,
so the true unique-expert count is lower: the routed term is an upper bound.

DSpark caveats, from the vLLM `amazon-fmr-ergo` sources (`DSparkSpeculator`, `DFlashSpeculator`,
`gpu/model_runner.py`, `gpu/cudagraph_utils.py`):

* The draft pass is one parallel block of `num_query_per_req = num_speculative_tokens` query
  tokens (anchor-as-first) plus a Markov loop over `range(num_speculative_tokens)`. Its FULL
  CUDA graph is captured for that single query length. `propose(num_speculative_tokens=...)`
  only honors 0 (skip). So the drafter always drafts K_max; a smaller runtime k is truncation
  (`draft_tokens[:, k:] = -1` in the runner). Truncation keeps acceptance exact (same first k
  drafts) but saves none of the draft cost.
* Target verify graphs are captured only at `decode_query_len = K_max + 1`. A step with
  k < K_max is not "uniform decode" and leaves the FULL decode graph. Runtime adaptive K on
  the current image therefore needs a runner patch that captures decode graphs at
  q = k + 1 for every k in `captured_ks` (upstream vLLM's `reachable_depths` path does this).
* Anchor-as-first means K query tokens per block, so K <= block_size (8). `render.py`
  already serves non-EXL3 profiles at K = block_size = 8. The EXL3 profile runs K = 7.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

NUM_EXPERTS = 256
TOP_K = 8
MOE_LAYERS = 63
DSPARK_BLOCK_SIZE = 8  # config/cluster.json dspark_architecture.block_size

DynamicSDSchedule = list[tuple[int, int, int]]


def expected_unique_experts(tokens: float, num_experts: int = NUM_EXPERTS, top_k: int = TOP_K) -> float:
    """E_u(T): expected distinct experts one MoE layer reads for T routed tokens."""
    if tokens < 0:
        raise ValueError("tokens must be >= 0")
    return num_experts * (1.0 - ((num_experts - top_k) / num_experts) ** tokens)


@dataclass(frozen=True)
class GB10Timing:
    """Measured TP4 GB10 timings. Calibration knobs, not physics constants."""

    step_ms_k7_short: float = 131.0  # code bench, B=1, K=7, short ctx
    fixed_ms_short: float = 55.0  # measured 50-60 ms
    fixed_ms_long: float = 80.0  # measured 75-85 ms at long_ctx
    long_ctx: int = 70_000
    expert_mib_per_rank: float = 5.0  # one routed expert, one layer, one rank
    per_token_ms: float = 0.0  # DRAM-only model until per-token compute term is measured

    @property
    def routed_ms_k7(self) -> float:
        return self.step_ms_k7_short - self.fixed_ms_short

    @property
    def ctx_ms_per_token(self) -> float:
        # Linear per-request context cost between two measured points
        return (self.fixed_ms_long - self.fixed_ms_short) / self.long_ctx

    @property
    def effective_gib_per_s(self) -> float:
        """Routed-weight bandwidth implied by the K=7 anchor (per rank)."""
        return routed_gib(7) / (self.routed_ms_k7 / 1000.0)


GB10_TIMING = GB10Timing()


def routed_gib(k: int, batch_size: int = 1, timing: GB10Timing = GB10_TIMING) -> float:
    """Routed expert bytes one rank reads per verify step, in GiB."""
    mib = expected_unique_experts(batch_size * (k + 1)) * timing.expert_mib_per_rank * MOE_LAYERS
    return mib / 1024.0


def _check_k(k: int) -> None:
    if not 1 <= k <= DSPARK_BLOCK_SIZE:
        raise ValueError(f"k={k} outside DSpark range 1..{DSPARK_BLOCK_SIZE}")


def estimate_step_ms(
    k: int, context_len: int = 0, batch_size: int = 1, timing: GB10Timing = GB10_TIMING
) -> float:
    """Predicted verify+draft step time in ms."""
    _check_k(k)
    if batch_size < 1 or context_len < 0:
        raise ValueError("batch_size must be >= 1 and context_len >= 0")
    tokens = batch_size * (k + 1)
    fixed = timing.fixed_ms_short + batch_size * context_len * timing.ctx_ms_per_token
    routed = timing.routed_ms_k7 * expected_unique_experts(tokens) / expected_unique_experts(8)
    return fixed + routed + timing.per_token_ms * tokens


def tokens_per_step(pos_accept_rates: Sequence[float], k: int) -> float:
    """Mean tokens emitted per request per step: bonus token + expected accepted drafts."""
    if k > len(pos_accept_rates):
        raise ValueError(f"k={k} needs {k} acceptance positions, got {len(pos_accept_rates)}")
    return 1.0 + sum(pos_accept_rates[:k])


def predict_tok_s(
    pos_accept_rates: Sequence[float],
    k: int,
    context_len: int = 0,
    batch_size: int = 1,
    timing: GB10Timing = GB10_TIMING,
) -> float:
    """Aggregate decode tok/s across the batch."""
    step = estimate_step_ms(k, context_len, batch_size, timing)
    return batch_size * tokens_per_step(pos_accept_rates, k) / step * 1000.0


def optimal_k_for_acceptance(
    pos_accept_rates: Sequence[float],
    context_len: int = 0,
    batch_size: int = 1,
    candidate_ks: Iterable[int] | None = None,
    timing: GB10Timing = GB10_TIMING,
) -> tuple[int, dict[int, float]]:
    """Return (best k, {k: predicted tok/s}) over candidate_ks (default 1..len(rates))."""
    ks = list(candidate_ks) if candidate_ks is not None else list(range(1, len(pos_accept_rates) + 1))
    if not ks:
        raise ValueError("no candidate k")
    tput = {k: predict_tok_s(pos_accept_rates, k, context_len, batch_size, timing) for k in ks}
    return max(tput, key=tput.__getitem__), tput


def implied_step_ms(pos_accept_rates: Sequence[float], tok_s: float) -> float:
    """Step time a measured (curve, tok/s) pair implies at the curve's full depth."""
    return tokens_per_step(pos_accept_rates, len(pos_accept_rates)) / tok_s * 1000.0


def geometric_rates(alpha: float, k: int) -> list[float]:
    return [alpha ** (i + 1) for i in range(k)]


def fit_geometric_alpha(mean_accepted: float, k: int) -> float:
    """Solve sum_{i=1..k} alpha**i = mean_accepted for alpha in [0, 1] (bisection)."""
    _check_k(k)
    if mean_accepted <= 0.0:
        return 0.0
    if mean_accepted >= k:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if sum(geometric_rates(mid, k)) < mean_accepted:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class AdaptiveKController:
    """Scheduler-side depth controller. Pure Python, no tensors, no GPU sync.

    It consumes the per-step draft/accept counts the scheduler already holds on CPU
    (same arguments as vLLM's `AcceptanceLengthController.observe_batch`) and only ever
    returns a k from `captured_ks`, so no new CUDA graph is needed at runtime.

    State is one EMA of accepted drafts per request-step at the current k. At each decision
    it fits a geometric per-position acceptance alpha to that EMA, predicts tok/s for every
    captured k with `predict_tok_s`, and moves only when the best k beats the current one
    by more than `min_gain` (hysteresis). On a move the EMA is re-expressed at the new depth.
    No decision before 1/ema_beta samples. At B=1 per-step accepted counts are very noisy:
    beta=0.05 flapped 13-26 times per 5000 simulated steps on the 70K chat curves, beta=0.01
    switches at most 3 times while reacting within ~110 steps.
    """

    def __init__(
        self,
        captured_ks: Sequence[int] = (4, 5, 7),
        *,
        initial_k: int | None = None,
        ema_beta: float = 0.01,
        decision_interval: int = 16,
        min_gain: float = 0.03,
        context_len: int = 0,
        timing: GB10Timing = GB10_TIMING,
    ) -> None:
        ks = sorted(set(int(k) for k in captured_ks))
        if not ks:
            raise ValueError("captured_ks must not be empty")
        for k in ks:
            _check_k(k)
        if not 0.0 < ema_beta <= 1.0:
            raise ValueError("ema_beta must be in (0, 1]")
        if decision_interval < 1 or min_gain < 0.0:
            raise ValueError("decision_interval must be >= 1 and min_gain >= 0")
        self.captured_ks = tuple(ks)
        self.k = ks[-1] if initial_k is None else initial_k
        if self.k not in self.captured_ks:
            raise ValueError(f"initial_k={self.k} not in captured_ks={self.captured_ks}")
        self.ema_beta = ema_beta
        self.decision_interval = decision_interval
        self.min_gain = min_gain
        self.context_len = context_len
        self.timing = timing
        self.mean_accepted: float | None = None
        self.batch_size = 1
        self._steps = 0

    @property
    def acceptance_rate(self) -> float | None:
        return None if self.mean_accepted is None else self.mean_accepted / self.k

    @property
    def alpha(self) -> float | None:
        return None if self.mean_accepted is None else fit_geometric_alpha(self.mean_accepted, self.k)

    def predicted_tok_s(self) -> dict[int, float]:
        rates = geometric_rates(self.alpha or 0.0, self.captured_ks[-1])
        return {
            k: predict_tok_s(rates, k, self.context_len, self.batch_size, self.timing)
            for k in self.captured_ks
        }

    def observe(
        self,
        num_drafts: int,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        context_len: int | None = None,
    ) -> int:
        """Record one scheduler step; return the k to schedule next."""
        if num_drafts < 0 or num_draft_tokens < 0 or num_accepted_tokens < 0:
            raise ValueError("speculative decoding counts must be non-negative")
        if num_accepted_tokens > num_draft_tokens:
            raise ValueError("num_accepted_tokens must not exceed num_draft_tokens")
        if context_len is not None:
            self.context_len = context_len
        # Skip empty steps and steps drafted at another depth (async-scheduling lag after a
        # switch, or requests capped near max_model_len): they would bias the EMA.
        if num_drafts == 0 or num_draft_tokens != num_drafts * self.k:
            return self.k
        self.batch_size = num_drafts
        self._steps += 1
        # Bias-corrected EMA: a plain mean until 1/beta samples, then a fixed-weight EMA.
        w = max(self.ema_beta, 1.0 / self._steps)
        m = num_accepted_tokens / num_drafts
        self.mean_accepted = m if self.mean_accepted is None else (1 - w) * self.mean_accepted + w * m
        if self._steps * self.ema_beta < 1.0 or self._steps % self.decision_interval:
            return self.k
        tput = self.predicted_tok_s()
        best = max(tput, key=tput.__getitem__)
        if best != self.k and tput[best] > tput[self.k] * (1.0 + self.min_gain):
            self.mean_accepted = sum(geometric_rates(self.alpha or 0.0, best))
            self.k = best
        return self.k


def validate_dynamic_sd_schedule(schedule: object) -> DynamicSDSchedule:
    """Same rules as vLLM's `validate_and_normalize_dynamic_sd_schedule`, plus k <= block_size."""
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("schedule must be a non-empty list of (start, end, k) entries")
    parsed: DynamicSDSchedule = []
    for entry in schedule:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            raise ValueError("each entry must be a 3-item sequence: (start, end, k)")
        start, end, k = (int(x) for x in entry)
        if start <= 0 or end <= 0:
            raise ValueError(f"batch-size range ({start}, {end}) must be positive")
        if start > end:
            raise ValueError(f"range start must be <= end for ({start}, {end}, {k})")
        if not 0 <= k <= DSPARK_BLOCK_SIZE:
            raise ValueError(f"k={k} outside 0..{DSPARK_BLOCK_SIZE}")
        parsed.append((start, end, k))
    parsed.sort(key=lambda e: e[0])
    prev_end = 0
    for start, end, _ in parsed:
        if start <= prev_end:
            raise ValueError("batch-size ranges must be non-overlapping and sorted")
        prev_end = end
    if parsed[0][0] != 1:
        raise ValueError("the first batch-size range must start at 1")
    return parsed


def num_speculative_tokens_per_batch_size(
    pos_accept_rates: Sequence[float],
    max_batch_size: int,
    captured_ks: Sequence[int] = (4, 5, 7),
    context_len: int = 0,
    timing: GB10Timing = GB10_TIMING,
) -> DynamicSDSchedule:
    """Model-optimal k per batch size as vLLM's `num_speculative_tokens_per_batch_size`.

    With per_token_ms=0 the DRAM law saturates at large B*T and over-favors large k;
    calibrate `timing.per_token_ms` from a B>1 profile before trusting B >= 4 entries.
    """
    if max_batch_size < 1:
        raise ValueError("max_batch_size must be >= 1")
    schedule: DynamicSDSchedule = []
    for b in range(1, max_batch_size + 1):
        k, _ = optimal_k_for_acceptance(pos_accept_rates, context_len, b, captured_ks, timing)
        if schedule and schedule[-1][2] == k:
            schedule[-1] = (schedule[-1][0], b, k)
        else:
            schedule.append((b, b, k))
    return validate_dynamic_sd_schedule(schedule)


# Measured acceptance curves on 4x DGX Spark (tp4-ring-exl3-250, K=7).
CODE_CURVE = (0.92, 0.80, 0.76, 0.74, 0.66, 0.55, 0.50)  # 42.8-45.1 tok/s, short ctx
LONG_CHAT_CURVES = (  # (curve, measured tok/s), temp 0.7, ~70K ctx
    ((0.741, 0.466, 0.345, 0.293, 0.190, 0.103, 0.052), 18.5),
    ((0.887, 0.661, 0.371, 0.258, 0.161, 0.113, 0.113), 22.2),
    ((0.684, 0.404, 0.281, 0.193, 0.123, 0.070, 0.035), 15.9),
    ((0.836, 0.623, 0.475, 0.443, 0.377, 0.279, 0.213), 25.8),
)


def report(ks: Sequence[int] = (2, 3, 4, 5, 6, 7)) -> str:
    """K-sweep table: code curve at short ctx, long-context chat windows at 70K (spec and live-calibrated)."""
    t = GB10_TIMING
    lines = [
        f"routed GiB/rank/step: " + "  ".join(f"K{k}={routed_gib(k):.2f}" for k in ks),
        f"step ms short ctx:    " + "  ".join(f"K{k}={estimate_step_ms(k):.1f}" for k in ks),
        f"step ms 70K ctx:      " + "  ".join(f"K{k}={estimate_step_ms(k, t.long_ctx):.1f}" for k in ks),
        f"implied routed bandwidth: {t.effective_gib_per_s:.1f} GiB/s/rank",
        "",
        "curve                     " + "".join(f"{'K' + str(k):>7}" for k in ks) + "   best",
    ]
    rows: list[tuple[str, list[float]]] = [("code (short ctx)", [predict_tok_s(CODE_CURVE, k) for k in ks])]
    for i, (curve, meas) in enumerate(LONG_CHAT_CURVES, 1):
        rows.append((f"chat w{i} 70K spec", [predict_tok_s(curve, k, t.long_ctx) for k in ks]))
        live = GB10Timing(fixed_ms_long=implied_step_ms(curve, meas) - t.routed_ms_k7)
        rows.append((f"chat w{i} 70K live", [predict_tok_s(curve, k, t.long_ctx, timing=live) for k in ks]))
    for name, vals in rows:
        best = ks[max(range(len(ks)), key=vals.__getitem__)]
        lines.append(f"{name:<26}" + "".join(f"{v:7.1f}" for v in vals) + f"   K{best}")
    lines.append("")
    lines.append("static K worst-case regret vs per-curve best (code + 4 live chat rows):")
    regret_rows = [vals for name, vals in rows if not name.endswith("spec")]
    for j, k in enumerate(ks):
        worst = max(1 - vals[j] / max(vals) for vals in regret_rows)
        lines.append(f"  K{k}: {worst * 100:5.1f}%")
    adaptive = [max(vals[ks.index(k)] for k in (4, 5, 7)) for vals in regret_rows]
    for static in (5, 7):
        gains = "  ".join(f"{a / vals[ks.index(static)] - 1:+.1%}" for a, vals in zip(adaptive, regret_rows))
        lines.append(f"adaptive (4,5,7) vs static K{static} [code, w1..w4 live]: {gains}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
