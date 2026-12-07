"""Tests for the DSpark adaptive-K throughput model and controller (CPU only)."""

from __future__ import annotations

import itertools
import random
import unittest

from spark_ergo.config import load_cluster_config
from spark_ergo.vllm_plugin.dspark_adaptive import (
    LONG_CHAT_CURVES,
    CODE_CURVE,
    DSPARK_BLOCK_SIZE,
    GB10Timing,
    AdaptiveKController,
    estimate_step_ms,
    expected_unique_experts,
    fit_geometric_alpha,
    geometric_rates,
    implied_step_ms,
    num_speculative_tokens_per_batch_size,
    optimal_k_for_acceptance,
    predict_tok_s,
    report,
    routed_gib,
    tokens_per_step,
    validate_dynamic_sd_schedule,
)

LONG = 70_000


def _sample_accepted(rng: random.Random, curve, k: int) -> int:
    # P(accepted >= i+1) = curve[i] for a non-increasing curve: one uniform draw is exact.
    u = rng.random()
    return sum(1 for p in curve[:k] if u < p)


def _drive(ctrl: AdaptiveKController, curve, steps: int, seed: int = 0) -> list[int]:
    rng = random.Random(seed)
    ks = []
    for _ in range(steps):
        k = ctrl.k
        ks.append(ctrl.observe(1, k, _sample_accepted(rng, curve, k)))
    return ks


class TestUniqueExpertLaw(unittest.TestCase):
    def test_edges(self) -> None:
        self.assertEqual(expected_unique_experts(0), 0.0)
        self.assertAlmostEqual(expected_unique_experts(1), 8.0, places=12)
        self.assertLess(expected_unique_experts(10_000), 256.0 + 1e-9)

    def test_matches_brute_force_enumeration(self) -> None:
        # Exact expectation over every routing outcome: E=6 experts, top-2, T=3 tokens.
        combos = list(itertools.combinations(range(6), 2))
        total = sum(len(set(a) | set(b) | set(c)) for a, b, c in itertools.product(combos, repeat=3))
        self.assertAlmostEqual(expected_unique_experts(3, 6, 2), total / len(combos) ** 3, places=12)

    def test_ergo_values_and_dram_savings(self) -> None:
        e8, e6, e5 = (expected_unique_experts(t) for t in (8, 6, 5))
        self.assertAlmostEqual(e8, 57.4208, places=3)
        self.assertAlmostEqual(e6, 44.4026, places=3)
        self.assertAlmostEqual(e5, 37.5769, places=3)
        self.assertAlmostEqual(e6 / e8 - 1, -0.2267, places=3)
        self.assertAlmostEqual(e5 / e8 - 1, -0.3456, places=3)
        # 315 MiB per unique expert across 63 layers on one rank.
        self.assertAlmostEqual(routed_gib(7), e8 * 315 / 1024, places=9)
        self.assertAlmostEqual(routed_gib(7), 17.66, places=2)


class TestStepModel(unittest.TestCase):
    def test_anchors(self) -> None:
        self.assertAlmostEqual(estimate_step_ms(7), 131.0, places=9)
        self.assertAlmostEqual(estimate_step_ms(7, LONG), 156.0, places=9)
        # Implied routed bandwidth is below GB10's 273 GB/s LPDDR5x peak.
        self.assertLess(GB10Timing().effective_gib_per_s * 2**30 / 1e9, 273.0)

    def test_monotone_and_bounds(self) -> None:
        steps = [estimate_step_ms(k, LONG) for k in range(1, 9)]
        self.assertEqual(steps, sorted(steps))
        self.assertGreater(estimate_step_ms(7, 0, 2), estimate_step_ms(7))
        for bad in (0, DSPARK_BLOCK_SIZE + 1):
            with self.assertRaises(ValueError):
                estimate_step_ms(bad)
        with self.assertRaises(ValueError):
            estimate_step_ms(5, 0, 0)

    def test_per_token_term(self) -> None:
        t = GB10Timing(per_token_ms=1.5)
        self.assertAlmostEqual(estimate_step_ms(5, timing=t) - estimate_step_ms(5), 1.5 * 6, places=9)


class TestAcceptanceCurves(unittest.TestCase):
    def test_tokens_per_step_matches_reported_lengths(self) -> None:
        self.assertAlmostEqual(tokens_per_step(CODE_CURVE, 7), 5.93, places=9)
        for (curve, _), want in zip(LONG_CHAT_CURVES, (3.19, 3.564, 2.79, 4.246)):
            self.assertAlmostEqual(tokens_per_step(curve, 7), want, places=9)
        with self.assertRaises(ValueError):
            tokens_per_step(CODE_CURVE, 8)

    def test_code_prediction_near_measured(self) -> None:
        pred = predict_tok_s(CODE_CURVE, 7)
        self.assertAlmostEqual(pred, 5.93 / 0.131, places=9)
        self.assertLess(abs(pred / 45.1 - 1), 0.01)  # measured 42.8-45.1 tok/s

    def test_live_calibration_reproduces_measured_tok_s(self) -> None:
        for curve, meas in LONG_CHAT_CURVES:
            live = GB10Timing(fixed_ms_long=implied_step_ms(curve, meas) - GB10Timing().routed_ms_k7)
            self.assertAlmostEqual(predict_tok_s(curve, 7, LONG, timing=live), meas, places=9)

    def test_optimal_k_code_is_7(self) -> None:
        k, tput = optimal_k_for_acceptance(CODE_CURVE)
        self.assertEqual(k, 7)
        self.assertEqual(list(tput), list(range(1, 8)))
        self.assertEqual([tput[k] for k in range(1, 8)], sorted(tput.values()))

    def test_optimal_k_long_chat(self) -> None:
        bests = []
        for curve, meas in LONG_CHAT_CURVES:
            live = GB10Timing(fixed_ms_long=implied_step_ms(curve, meas) - GB10Timing().routed_ms_k7)
            for timing in (GB10Timing(), live):
                k, tput = optimal_k_for_acceptance(curve, LONG, timing=timing)
                bests.append(k)
                self.assertGreaterEqual(tput[5], tput[7] * 0.985)  # K=5 never loses >1.5% to K=7
        self.assertEqual(bests, [4, 5, 4, 4, 4, 4, 6, 6])
        mean_curve = [sum(c[i] for c, _ in LONG_CHAT_CURVES) / 4 for i in range(7)]
        self.assertEqual(optimal_k_for_acceptance(mean_curve, LONG)[0], 5)

    def test_report_runs(self) -> None:
        text = report()
        self.assertIn("code (short ctx)", text)
        self.assertIn("adaptive (4,5,7)", text)


class TestGeometricFit(unittest.TestCase):
    def test_round_trip_and_edges(self) -> None:
        for alpha in (0.3, 0.7, 0.912):
            for k in (3, 5, 7):
                self.assertAlmostEqual(fit_geometric_alpha(sum(geometric_rates(alpha, k)), k), alpha, places=9)
        self.assertEqual(fit_geometric_alpha(0.0, 5), 0.0)
        self.assertEqual(fit_geometric_alpha(5.0, 5), 1.0)

    def test_fit_tracks_measured_curves(self) -> None:
        # Geometric extrapolation from 4 observed positions predicts the 7-position total within 12%.
        for curve in [CODE_CURVE] + [c for c, _ in LONG_CHAT_CURVES]:
            alpha = fit_geometric_alpha(sum(curve[:4]), 4)
            self.assertLess(abs(sum(geometric_rates(alpha, 7)) / sum(curve) - 1), 0.12)


class TestAdaptiveKController(unittest.TestCase):
    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            AdaptiveKController(())
        with self.assertRaises(ValueError):
            AdaptiveKController((4, 9))
        with self.assertRaises(ValueError):
            AdaptiveKController((4, 5, 7), initial_k=6)
        ctrl = AdaptiveKController()
        with self.assertRaises(ValueError):
            ctrl.observe(1, 7, 8)
        with self.assertRaises(ValueError):
            ctrl.observe(-1, 0, 0)

    def test_code_stays_at_7(self) -> None:
        ctrl = AdaptiveKController((4, 5, 7))
        self.assertEqual(set(_drive(ctrl, CODE_CURVE, 2000)), {7})

    def test_code_climbs_from_4_to_7(self) -> None:
        ctrl = AdaptiveKController((4, 5, 7), initial_k=4)
        ks = _drive(ctrl, CODE_CURVE, 2000)
        self.assertEqual(ks[-1], 7)
        self.assertTrue(set(ks) <= {4, 5, 7})

    def test_chat_drops_from_7(self) -> None:
        for i, (curve, _) in enumerate(LONG_CHAT_CURVES[:3]):
            ctrl = AdaptiveKController((4, 5, 7), context_len=LONG)
            ks = _drive(ctrl, curve, 3000, seed=i)
            self.assertIn(ks[-1], (4, 5), f"window {i + 1}")

    def test_hysteresis_limits_switching(self) -> None:
        # Window 4 sits on the K5/K7 boundary: no hysteresis flaps, 3% margin holds still.
        curve = LONG_CHAT_CURVES[3][0]
        flappy = AdaptiveKController((4, 5, 7), context_len=LONG, min_gain=0.0, decision_interval=1, ema_beta=0.2)
        stable = AdaptiveKController((4, 5, 7), context_len=LONG)
        switches = lambda ks: sum(a != b for a, b in zip(ks, ks[1:]))
        n_flappy = switches(_drive(flappy, curve, 5000, seed=7))
        n_stable = switches(_drive(stable, curve, 5000, seed=7))
        self.assertLessEqual(n_stable, 2)
        self.assertGreater(n_flappy, 10 * max(n_stable, 1))

    def test_stale_and_empty_steps_ignored(self) -> None:
        ctrl = AdaptiveKController((4, 5, 7), decision_interval=1)
        self.assertEqual(ctrl.observe(0, 0, 0), 7)
        self.assertEqual(ctrl.observe(2, 10, 0), 7)  # drafted at k=5: stale, skipped
        self.assertIsNone(ctrl.mean_accepted)
        ctrl.observe(2, 14, 12)
        self.assertAlmostEqual(ctrl.mean_accepted, 6.0)
        self.assertAlmostEqual(ctrl.acceptance_rate, 6.0 / 7)
        self.assertEqual(ctrl.batch_size, 2)

    def test_switch_reexpresses_ema(self) -> None:
        ctrl = AdaptiveKController((3, 7), decision_interval=1, ema_beta=1.0, context_len=LONG)
        ctrl.observe(1, 7, 1)  # very low acceptance at 70K -> drop to 3
        self.assertEqual(ctrl.k, 3)
        self.assertLessEqual(ctrl.mean_accepted, 1.0)
        self.assertAlmostEqual(ctrl.alpha, fit_geometric_alpha(1.0, 7), places=6)


class TestBatchSizeSchedule(unittest.TestCase):
    def test_schedule_shape(self) -> None:
        sched = num_speculative_tokens_per_batch_size(LONG_CHAT_CURVES[0][0], 8, (4, 5, 7), LONG)
        self.assertEqual(sched[0][0], 1)
        self.assertEqual(sched[-1][1], 8)
        self.assertEqual(sched[0][2], 4)
        for (_, end, k), (start, _, k2) in zip(sched, sched[1:]):
            self.assertEqual(start, end + 1)
            self.assertNotEqual(k, k2)
        self.assertEqual(validate_dynamic_sd_schedule([list(e) for e in sched]), sched)
        self.assertEqual(num_speculative_tokens_per_batch_size(CODE_CURVE, 4), [(1, 4, 7)])

    def test_validation_matches_vllm_rules(self) -> None:
        self.assertEqual(validate_dynamic_sd_schedule([[9, 16, 3], (1, 8, 5)]), [(1, 8, 5), (9, 16, 3)])
        self.assertEqual(validate_dynamic_sd_schedule([(1, 4, 7), (32, 64, 0)]), [(1, 4, 7), (32, 64, 0)])
        for bad in (None, [], [(1, 4)], [(0, 4, 5)], [(1, 4, 5), (4, 8, 5)], [(2, 4, 5)],
                    [(5, 4, 5)], [(1, 4, -1)], [(1, 4, DSPARK_BLOCK_SIZE + 1)], "1,4,5"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                validate_dynamic_sd_schedule(bad)
        with self.assertRaises(ValueError):
            num_speculative_tokens_per_batch_size(CODE_CURVE, 0)


class TestClusterConfig(unittest.TestCase):
    def test_block_size_and_profile_k(self) -> None:
        cfg = load_cluster_config()
        self.assertEqual(cfg["dspark_architecture"]["block_size"], DSPARK_BLOCK_SIZE)
        k = cfg["profiles"]["tp4-ring-exl3-250"]["num_speculative_tokens"]
        self.assertTrue(1 <= k <= DSPARK_BLOCK_SIZE)
        self.assertEqual(cfg["architecture"]["num_experts"], 256)
        self.assertEqual(cfg["architecture"]["num_experts_per_tok"], 8)


if __name__ == "__main__":
    unittest.main()
