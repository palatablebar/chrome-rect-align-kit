"""Unit tests for burn_edge_arbiter overflow-safe weights and outlier quarantine."""

from __future__ import annotations

import math
import unittest

from chrome_rect_align.anode_jig_loader import (
    JigCurrentSample,
    LoaderPolicy,
    ingest_jig_samples,
)
from chrome_rect_align.bath_ampere_norm import (
    BathNormRule,
    normalize_tank_samples,
)
from chrome_rect_align.burn_edge_arbiter import (
    BurnArbiterPolicy,
    BurnEdgeArbiter,
    compute_bus_disturbance,
    compute_stable_risk_weights,
    decide_suspect_intervention,
    evaluate_tank_burn_risk,
    tuning_exclusion_keys,
)
from chrome_rect_align.tank_cell_reducer import (
    reduce_shard,
    summarize_accumulator,
    to_baseline_stats,
)


class TestBurnEdgeArbiter(unittest.TestCase):
    """Verify overflow/underflow-safe weighting, quarantine thresholds, and mask exclusion."""

    def test_extreme_positive_and_negative_scores_never_overflow_or_underflow(self) -> None:
        weights_pos = compute_stable_risk_weights([1200.0, 1199.0, -1200.0])
        weights_neg = compute_stable_risk_weights([-1500.0, -1501.0, -2000.0])
        self.assertTrue(all(math.isfinite(w) and 0.0 <= w <= 1.0 for w in weights_pos))
        self.assertTrue(all(math.isfinite(w) and 0.0 <= w <= 1.0 for w in weights_neg))
        self.assertAlmostEqual(math.fsum(weights_pos), 1.0, places=12)
        self.assertAlmostEqual(math.fsum(weights_neg), 1.0, places=12)
        self.assertGreater(weights_pos[0], weights_pos[1])
        self.assertGreater(weights_neg[0], weights_neg[1])

    def test_non_finite_scores_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_stable_risk_weights([1.0, float("nan")])
        with self.assertRaises(ValueError):
            compute_stable_risk_weights([float("inf"), 0.0])

    def test_edge_burn_spike_is_quarantined_deterministically(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 1e8 + 1.0, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 1e8 - 1.0, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J3", 3, 9000, 1e8 + 0.5, 55.1),
            JigCurrentSample("TANK-CR01", "S1", "J-BURN", 4, 9000, 1e8 + 300.0, 62.0),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        norm = normalize_tank_samples(
            "TANK-CR01", part.all_in_window, BathNormRule(rule_version=1, target_cd_ma=1e8)
        )
        summary = summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 1))
        report = evaluate_tank_burn_risk(norm, summary, BurnArbiterPolicy(rule_version=1))
        self.assertEqual(report.quarantined_count, 1)
        self.assertAlmostEqual(report.weight_sum, 1.0, places=12)
        burn_ids = [d.jig_id for d in report.decisions if d.status == "BURN_QUARANTINED"]
        self.assertEqual(burn_ids, ["J-BURN"])

    def test_masked_jigs_excluded_from_risk_weight_denominator(self) -> None:
        wm = 10_000
        clean = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 1e8 + 2.0, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 1e8 + 15.0, 56.0),
        ]
        padded = clean + [
            JigCurrentSample("TANK-CR01", "S1", "DUMMY", 3, 9000, 1e8 + 5000.0, 99.0, is_dummy_cathode=True)
        ]
        rule = BathNormRule(rule_version=1, target_cd_ma=1e8)
        policy = BurnArbiterPolicy(rule_version=1)

        p_clean = ingest_jig_samples(clean, LoaderPolicy(wm))
        r_clean = evaluate_tank_burn_risk(
            normalize_tank_samples("TANK-CR01", p_clean.all_in_window, rule),
            summarize_accumulator(reduce_shard("TANK-CR01", p_clean.all_in_window, 1)),
            policy,
        )
        p_pad = ingest_jig_samples(padded, LoaderPolicy(wm))
        r_pad = evaluate_tank_burn_risk(
            normalize_tank_samples("TANK-CR01", p_pad.all_in_window, rule),
            summarize_accumulator(reduce_shard("TANK-CR01", p_pad.all_in_window, 1)),
            policy,
        )
        active_clean = [d.risk_weight for d in r_clean.decisions if d.status != "MASKED"]
        active_pad = [d.risk_weight for d in r_pad.decisions if d.status != "MASKED"]
        self.assertEqual(active_clean, active_pad)
        masked_decisions = [d for d in r_pad.decisions if d.status == "MASKED"]
        self.assertEqual(len(masked_decisions), 1)
        self.assertEqual(masked_decisions[0].risk_weight, 0.0)

    def test_policy_switch_tightens_burn_quarantine_threshold(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 1e8 + 5.0, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 1e8 + 90.0, 56.5),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(wm))
        arbiter = BurnEdgeArbiter(BurnArbiterPolicy(rule_version=1, burn_score_threshold=10.0))
        r1 = arbiter.evaluate(
            normalize_tank_samples("TANK-CR01", part.all_in_window, BathNormRule(1, 1e8)),
            summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 1)),
        )
        arbiter.switch_policy(BurnArbiterPolicy(rule_version=2, burn_score_threshold=1.5))
        r2 = arbiter.evaluate(
            normalize_tank_samples("TANK-CR01", part.all_in_window, BathNormRule(2, 1e8)),
            summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 2)),
        )
        self.assertEqual(r1.quarantined_count, 0)
        self.assertGreaterEqual(r2.quarantined_count, 1)

    def test_empty_batch_returns_zero_weight_sum_report(self) -> None:
        part = ingest_jig_samples([], LoaderPolicy(10_000))
        norm = normalize_tank_samples("TANK-CR01", part.all_in_window, BathNormRule(1, 1e8))
        summary = summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 1))
        report = evaluate_tank_burn_risk(norm, summary, BurnArbiterPolicy(1))
        self.assertEqual(report.active_count, 0)
        self.assertEqual(report.weight_sum, 0.0)
        self.assertEqual(report.decisions, ())

    def test_rule_version_mismatch_rejected(self) -> None:
        part = ingest_jig_samples([], LoaderPolicy(10_000))
        norm = normalize_tank_samples("TANK-CR01", part.all_in_window, BathNormRule(1, 1e8))
        summary = summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 1))
        with self.assertRaises(ValueError):
            evaluate_tank_burn_risk(norm, summary, BurnArbiterPolicy(2))


class TestSuspectIntervention(unittest.TestCase):
    """Verify suspect-band ruling: intervene now vs defer, with quantified basis."""

    def _report(self, suspect_cd: float, suspect_area: float, normal_area: float, wm: int = 10_000):
        samples = [
            JigCurrentSample("TANK-CR01", "S1", f"J-N{i}", i, 9_000 + i, 1e8 + d, 55.0,
                             cathode_area_dm2=normal_area)
            for i, d in enumerate((-20.0, -10.0, 10.0, 20.0))
        ]
        samples.append(
            JigCurrentSample("TANK-CR01", "S1", "J-SUSPECT", 99, 9_100, 1e8 + suspect_cd, 55.0,
                             cathode_area_dm2=suspect_area)
        )
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        acc = reduce_shard("TANK-CR01", part.all_in_window, 1)
        norm = normalize_tank_samples(
            "TANK-CR01", part.all_in_window, BathNormRule(1, 1e8),
            precomputed_stats=to_baseline_stats(acc),
        )
        return evaluate_tank_burn_risk(norm, summarize_accumulator(acc), BurnArbiterPolicy(1))

    @staticmethod
    def _suspect(report):
        return next(d for d in report.decisions if d.jig_id == "J-SUSPECT")

    def test_small_area_suspect_intervenes_now_with_low_disturbance(self) -> None:
        report = self._report(40.0, suspect_area=0.5, normal_area=2.0)
        decision = self._suspect(report)
        self.assertEqual(decision.status, "SUSPECT")
        self.assertEqual(decision.intervention, "INTERVENE_NOW")
        self.assertEqual(decision.intervention_reason, "low_bus_disturbance_preemptive")
        self.assertLessEqual(decision.bus_disturbance, 0.5)
        self.assertAlmostEqual(decision.area_share, 0.5 / 8.5, places=12)
        self.assertTrue(decision.excluded_from_tuning)
        self.assertEqual(report.suspect_count, 1)
        self.assertEqual(report.intervene_now_count, 1)
        self.assertEqual(tuning_exclusion_keys(report), {decision.canonical_key()})

    def test_large_area_suspect_defers_to_confirmation(self) -> None:
        report = self._report(40.0, suspect_area=20.0, normal_area=0.5)
        decision = self._suspect(report)
        self.assertEqual(decision.status, "SUSPECT")
        self.assertEqual(decision.intervention, "DEFER_CONFIRM")
        self.assertEqual(decision.intervention_reason, "bus_disturbance_above_budget")
        self.assertGreater(decision.bus_disturbance, 0.5)
        self.assertFalse(decision.excluded_from_tuning)
        self.assertEqual(report.intervene_now_count, 0)
        self.assertEqual(tuning_exclusion_keys(report), frozenset())

    def test_urgent_score_intervenes_regardless_of_disturbance(self) -> None:
        report = self._report(50.0, suspect_area=20.0, normal_area=0.5)
        decision = self._suspect(report)
        self.assertEqual(decision.status, "SUSPECT")
        self.assertEqual(decision.intervention, "INTERVENE_NOW")
        self.assertEqual(decision.intervention_reason, "imminent_burn_score_urgent")
        self.assertGreater(decision.bus_disturbance, 0.5)

    def test_confirmed_burn_marks_already_excluded_not_suspect(self) -> None:
        report = self._report(300.0, suspect_area=1.0, normal_area=1.0)
        decision = self._suspect(report)
        self.assertEqual(decision.status, "BURN_QUARANTINED")
        self.assertEqual(decision.intervention, "NONE")
        self.assertEqual(decision.intervention_reason, "already_excluded_from_tuning")
        self.assertTrue(decision.excluded_from_tuning)

    def test_intervention_ruling_is_order_invariant(self) -> None:
        wm = 10_000
        base = self._report(40.0, suspect_area=0.5, normal_area=2.0, wm=wm)
        samples = [
            JigCurrentSample("TANK-CR01", "S1", f"J-N{i}", i, 9_000 + i, 1e8 + d, 55.0,
                             cathode_area_dm2=2.0)
            for i, d in enumerate((-20.0, -10.0, 10.0, 20.0))
        ]
        samples.append(
            JigCurrentSample("TANK-CR01", "S1", "J-SUSPECT", 99, 9_100, 1e8 + 40.0, 55.0,
                             cathode_area_dm2=0.5)
        )
        part = ingest_jig_samples(list(reversed(samples)), LoaderPolicy(watermark_ms=wm))
        acc = reduce_shard("TANK-CR01", part.all_in_window, 1)
        norm = normalize_tank_samples(
            "TANK-CR01", part.all_in_window, BathNormRule(1, 1e8),
            precomputed_stats=to_baseline_stats(acc),
        )
        shuffled = evaluate_tank_burn_risk(norm, summarize_accumulator(acc), BurnArbiterPolicy(1))
        self.assertEqual(base.decisions, shuffled.decisions)
        self.assertEqual(tuning_exclusion_keys(base), tuning_exclusion_keys(shuffled))

    def test_decide_suspect_intervention_boundaries(self) -> None:
        policy = BurnArbiterPolicy(rule_version=1)
        urgent = decide_suspect_intervention(0.91 * 3.2, 999.0, policy)
        self.assertEqual(urgent, ("INTERVENE_NOW", "imminent_burn_score_urgent"))
        cheap = decide_suspect_intervention(0.8 * 3.2, 0.1, policy)
        self.assertEqual(cheap, ("INTERVENE_NOW", "low_bus_disturbance_preemptive"))
        costly = decide_suspect_intervention(0.8 * 3.2, 5.0, policy)
        self.assertEqual(costly, ("DEFER_CONFIRM", "bus_disturbance_above_budget"))

    def test_bus_disturbance_exact_for_sole_contributor(self) -> None:
        from decimal import Decimal
        disturbance = compute_bus_disturbance(0.8, 2.0, Decimal("1.6"), Decimal("2.0"))
        self.assertEqual(float(disturbance), 0.8)

    def test_policy_rejects_invalid_suspect_band(self) -> None:
        with self.assertRaises(ValueError):
            BurnArbiterPolicy(rule_version=1, suspect_score_ratio=0.0)
        with self.assertRaises(ValueError):
            BurnArbiterPolicy(rule_version=1, suspect_score_ratio=0.9, urgent_score_ratio=0.8)
        with self.assertRaises(ValueError):
            BurnArbiterPolicy(rule_version=1, bus_disturbance_budget=0.0)

    def test_report_to_dict_exposes_intervention_basis(self) -> None:
        report = self._report(40.0, suspect_area=0.5, normal_area=2.0)
        payload = report.to_dict()
        self.assertEqual(payload["suspect_jigs"], ["J-SUSPECT"])
        self.assertEqual(payload["tuning_excluded_jigs"], ["J-SUSPECT"])
        self.assertEqual(len(payload["interventions"]), 1)
        entry = payload["interventions"][0]
        self.assertEqual(entry["jig_id"], "J-SUSPECT")
        self.assertEqual(entry["intervention"], "INTERVENE_NOW")
        self.assertIn("area_share", entry)
        self.assertIn("bus_disturbance", entry)


if __name__ == "__main__":
    unittest.main()
