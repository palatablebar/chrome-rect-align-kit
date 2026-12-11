"""End-to-end tests for area-weighted tuning, burn/pinhole tuning exit, and suspect intervention."""

from __future__ import annotations

import unittest

from chrome_rect_align.anode_jig_loader import JigCurrentSample
from chrome_rect_align.http_api import PlatingHttpRouter
from chrome_rect_align.workflow import PlatingAlignmentWorkflow

_WM = 1_700_000_100_000


def _normal_samples(count: int = 8) -> list[JigCurrentSample]:
    return [
        JigCurrentSample(
            "TANK-CR01", "SHARD-A", f"J-N{i}", i, _WM - 100 + i, 1e8 + float(i), 55.0,
            cathode_area_dm2=round(0.8 + 0.2 * i, 3),
        )
        for i in range(count)
    ]


def _mixed_samples() -> list[JigCurrentSample]:
    return _normal_samples() + [
        JigCurrentSample("TANK-CR01", "SHARD-B", "J-BURN", 90, _WM - 90, 1e8 + 300.0, 55.0,
                         cathode_area_dm2=1.5),
        JigCurrentSample("TANK-CR01", "SHARD-B", "J-PIN", 91, _WM - 89, 1e8 + 3.0, 58.0,
                         cathode_area_dm2=1.2),
    ]


def _suspect_samples(suspect_area: float, normal_area: float) -> list[JigCurrentSample]:
    samples = [
        JigCurrentSample("TANK-CR01", "SHARD-A", f"J-N{i}", i, _WM - 200 + i, 1e8 + d, 55.0,
                         cathode_area_dm2=normal_area)
        for i, d in enumerate((-20.0, -10.0, 10.0, 20.0))
    ]
    samples.append(
        JigCurrentSample("TANK-CR01", "SHARD-B", "J-SUSPECT", 99, _WM - 190, 1e8 + 40.0, 55.0,
                         cathode_area_dm2=suspect_area)
    )
    return samples


class TestTuningExitAndWeighting(unittest.TestCase):
    """Verify burn/pinhole jigs exit tuning and normal jigs weigh by area share."""

    def test_burn_and_pinhole_exit_this_batch_tuning(self) -> None:
        wf_mixed = PlatingAlignmentWorkflow(":memory:")
        wf_clean = PlatingAlignmentWorkflow(":memory:")
        try:
            mixed = wf_mixed.align_batch(_mixed_samples(), watermark_ms=_WM, commit_key="tuning-mixed")
            clean = wf_clean.align_batch(_normal_samples(), watermark_ms=_WM, commit_key="tuning-clean")
        finally:
            wf_mixed.close()
            wf_clean.close()
        mixed_tank = mixed.tank_results["TANK-CR01"]
        clean_tank = clean.tank_results["TANK-CR01"]
        self.assertEqual(mixed_tank["tuning"]["contributing_count"], 8)
        self.assertEqual(mixed_tank["tuning"]["excluded_count"], 2)
        self.assertEqual(mixed_tank["burn"]["tuning_excluded_jigs"], ["J-BURN", "J-PIN"])
        self.assertLess(
            abs(mixed_tank["gradient"]["raw_grad"] - clean_tank["gradient"]["raw_grad"]), 1e-12
        )
        self.assertLess(
            abs(mixed_tank["gradient"]["ampere_delta"] - clean_tank["gradient"]["ampere_delta"]), 1e-12
        )

    def test_small_area_spike_cannot_skew_bus_gradient(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            outcome = wf.align_batch(_mixed_samples(), watermark_ms=_WM, commit_key="tuning-areas")
        finally:
            wf.close()
        gradient = outcome.tank_results["TANK-CR01"]["gradient"]
        # Area-weighted mean of the 8 normal residuals (cd offsets 0..7 over scale 50,
        # areas 0.8..2.2) — the +300 burn spike contributes exactly nothing.
        areas = [0.8 + 0.2 * i for i in range(8)]
        expected = sum(a * (i / 50.0) for i, a in enumerate(areas)) / sum(areas)
        self.assertAlmostEqual(gradient["raw_grad"], expected, places=12)
        self.assertAlmostEqual(gradient["area_weight_sum"], sum(areas), places=9)

    def test_shuffled_arrival_and_replay_resume_match_full_batch(self) -> None:
        wf_ordered = PlatingAlignmentWorkflow(":memory:")
        wf_shuffled = PlatingAlignmentWorkflow(":memory:")
        try:
            ordered = wf_ordered.align_batch(_mixed_samples(), watermark_ms=_WM, commit_key="resume-ordered")
            shuffled = wf_shuffled.align_batch(
                list(reversed(_mixed_samples())), watermark_ms=_WM, commit_key="resume-shuffled"
            )
            replay = wf_ordered.align_batch(_mixed_samples(), watermark_ms=_WM, commit_key="resume-ordered")
        finally:
            wf_ordered.close()
            wf_shuffled.close()
        o_tank = ordered.tank_results["TANK-CR01"]
        s_tank = shuffled.tank_results["TANK-CR01"]
        self.assertEqual(o_tank["gradient"], s_tank["gradient"])
        self.assertEqual(o_tank["burn"], s_tank["burn"])
        self.assertEqual(o_tank["summary"]["digest"], s_tank["summary"]["digest"])
        # Interrupted resume: replaying the same commit_key is idempotent.
        r_tank = replay.tank_results["TANK-CR01"]
        self.assertTrue(r_tank["idempotent_replay"])
        self.assertEqual(r_tank["state_version"], o_tank["state_version"])
        self.assertEqual(replay.idempotent_replays, 1)


class TestSuspectInterventionWorkflow(unittest.TestCase):
    """Verify intervene-vs-defer rulings propagate through workflow and HTTP."""

    def test_small_area_suspect_isolated_immediately_with_basis(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            outcome = wf.align_batch(
                _suspect_samples(suspect_area=0.5, normal_area=2.0),
                watermark_ms=_WM, commit_key="suspect-small",
            )
        finally:
            wf.close()
        tank = outcome.tank_results["TANK-CR01"]
        self.assertEqual(tank["burn"]["suspect_jigs"], ["J-SUSPECT"])
        self.assertEqual(tank["burn"]["tuning_excluded_jigs"], ["J-SUSPECT"])
        self.assertEqual(tank["tuning"]["excluded_count"], 1)
        self.assertEqual(tank["tuning"]["contributing_count"], 4)
        entry = tank["burn"]["interventions"][0]
        self.assertEqual(entry["intervention"], "INTERVENE_NOW")
        self.assertEqual(entry["intervention_reason"], "low_bus_disturbance_preemptive")
        self.assertLessEqual(entry["bus_disturbance"], 0.5)
        self.assertGreater(entry["area_share"], 0.0)
        # With the suspect pre-emptively isolated, residuals -0.4..0.4 cancel out.
        self.assertAlmostEqual(tank["gradient"]["raw_grad"], 0.0, places=12)

    def test_large_area_suspect_defers_and_stays_in_tuning(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            outcome = wf.align_batch(
                _suspect_samples(suspect_area=20.0, normal_area=0.5),
                watermark_ms=_WM, commit_key="suspect-large",
            )
        finally:
            wf.close()
        tank = outcome.tank_results["TANK-CR01"]
        entry = tank["burn"]["interventions"][0]
        self.assertEqual(entry["intervention"], "DEFER_CONFIRM")
        self.assertEqual(entry["intervention_reason"], "bus_disturbance_above_budget")
        self.assertGreater(entry["bus_disturbance"], 0.5)
        self.assertEqual(tank["tuning"]["excluded_count"], 0)
        self.assertEqual(tank["tuning"]["contributing_count"], 5)

    def test_http_response_carries_intervention_basis(self) -> None:
        wf = PlatingAlignmentWorkflow(":memory:")
        try:
            router = PlatingHttpRouter(wf)
            payload = {
                "commit_key": "suspect-http",
                "watermark_ms": _WM,
                "samples": [s.to_dict() for s in _suspect_samples(suspect_area=0.5, normal_area=2.0)],
            }
            status, body = router.dispatch("POST", "/api/v1/plating/jigs", payload)
        finally:
            wf.close()
        self.assertEqual(status, 200)
        tank = body["tanks"]["TANK-CR01"]
        self.assertEqual(tank["burn"]["interventions"][0]["intervention"], "INTERVENE_NOW")
        self.assertEqual(tank["tuning"]["excluded_count"], 1)
        self.assertIn("area_weight_sum", tank["gradient"])


if __name__ == "__main__":
    unittest.main()
