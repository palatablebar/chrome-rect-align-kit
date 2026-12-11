"""Overflow-safe edge-burn risk weighting, outlier isolation, and suspect intervention."""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from chrome_rect_align.bath_ampere_norm.schemas import (
    NormalizedJigSample,
    NormalizedTankBatch,
)
from chrome_rect_align.tank_cell_reducer.schemas import TankCellSummary

from .schemas import (
    INTERVENTION_DEFER_CONFIRM,
    INTERVENTION_INTERVENE_NOW,
    INTERVENTION_NONE,
    REASON_ALREADY_EXCLUDED,
    REASON_DEFER_DISTURBANCE,
    REASON_LOW_DISTURBANCE,
    REASON_NOT_SUSPECT,
    REASON_URGENT_SCORE,
    STATUS_BURN_QUARANTINED,
    STATUS_MASKED,
    STATUS_NORMAL,
    STATUS_PINHOLE_DRIFT,
    STATUS_SUSPECT,
    BurnArbiterPolicy,
    JigBurnDecision,
    TankBurnReport,
)

_EXP_UNDERFLOW_FLOOR = -700.0
_CALC_PREC = 48


def compute_stable_risk_weights(scores: Sequence[float]) -> tuple[float, ...]:
    """Compute overflow/underflow-safe normalized exponential weights over arbitrary finite scores.

    Shifting scores by the maximum value guarantees all exponents are <= 0,
    preventing overflow on extreme positive spikes (+1200) and guaranteeing
    denominators >= 1.0 even when every score is deeply negative (-1200).
    """
    if not scores:
        return ()

    for score in scores:
        if not math.isfinite(score):
            raise ValueError(f"Non-finite burn risk score encountered: {score!r}")

    peak = max(scores)
    shifted_exps: list[float] = []
    for score in scores:
        delta = score - peak
        if delta < _EXP_UNDERFLOW_FLOOR:
            shifted_exps.append(0.0)
        else:
            shifted_exps.append(math.exp(delta))

    denom = math.fsum(shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(scores))
        return tuple(uniform for _ in scores)

    return tuple(val / denom for val in shifted_exps)


def score_normalized_sample(
    sample: NormalizedJigSample,
    tank_std_cd: float,
    policy: BurnArbiterPolicy,
) -> float:
    """Compute raw burn-edge severity score for an active normalized jig sample."""
    if sample.is_masked:
        return 0.0
    spread_term = abs(sample.z_cd)
    offset_term = policy.offset_weight * abs(sample.target_offset_ratio)
    temp_term = policy.temp_weight * abs(sample.z_temp)
    dispersion_bonus = 0.05 * min(tank_std_cd / 50.0, 2.0) if tank_std_cd > 0.0 else 0.0
    raw = (spread_term + offset_term + temp_term + dispersion_bonus) * policy.logit_scale
    return raw


def compute_bus_disturbance(
    suspect_residual: float,
    suspect_area: float,
    total_residual_weighted: Decimal,
    total_area: Decimal,
) -> Decimal:
    """Exact area-weighted tuning-gradient shift caused by isolating one jig.

    Given the tuning candidate sums S = sum(w_j * r_j) and W = sum(w_j),
    removing jig i moves the area-weighted mean residual from G = S / W to
    G' = (S - w_i * r_i) / (W - w_i). The returned disturbance is |G' - G|;
    when the suspect is the sole remaining contributor, G' is defined as 0.
    """
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        w_i = Decimal(str(suspect_area))
        r_i = Decimal(str(suspect_residual))
        if total_area <= 0:
            return Decimal("0")
        grad_with = total_residual_weighted / total_area
        remaining_area = total_area - w_i
        grad_without = (
            (total_residual_weighted - w_i * r_i) / remaining_area
            if remaining_area > 0
            else Decimal("0")
        )
        return abs(grad_without - grad_with)


def decide_suspect_intervention(
    raw_score: float,
    bus_disturbance: float,
    policy: BurnArbiterPolicy,
) -> tuple[str, str]:
    """Rule whether a suspect jig is isolated now or deferred to confirmation.

    Immediate intervention wins when the score is urgent (waiting would miss
    the disposal window) or when pre-emptive isolation stays within the bus
    disturbance budget (small-area jigs barely move the shared bus). Otherwise
    the ruling defers to the next confirmation window to avoid disturbing the
    bus, and the jig keeps contributing to this batch's tuning.
    """
    if raw_score >= policy.urgent_score_ratio * policy.burn_score_threshold:
        return INTERVENTION_INTERVENE_NOW, REASON_URGENT_SCORE
    if bus_disturbance <= policy.bus_disturbance_budget:
        return INTERVENTION_INTERVENE_NOW, REASON_LOW_DISTURBANCE
    return INTERVENTION_DEFER_CONFIRM, REASON_DEFER_DISTURBANCE


def evaluate_tank_burn_risk(
    batch: NormalizedTankBatch,
    summary: TankCellSummary,
    policy: BurnArbiterPolicy,
) -> TankBurnReport:
    """Evaluate burn-edge quarantine, pinhole drift, and suspect intervention for a tank."""
    if batch.rule_version != policy.rule_version:
        raise ValueError(
            f"Rule version mismatch in burn arbiter: batch={batch.rule_version} vs policy={policy.rule_version}"
        )

    ordered = sorted(batch.samples, key=lambda item: item.canonical_key())
    active_indices: list[int] = []
    active_scores: list[float] = []

    for idx, sample in enumerate(ordered):
        if sample.is_masked:
            continue
        active_indices.append(idx)
        active_scores.append(score_normalized_sample(sample, summary.std_cd, policy))

    active_weights = compute_stable_risk_weights(active_scores)
    weight_by_idx = {
        idx: (score, weight)
        for idx, score, weight in zip(active_indices, active_scores, active_weights)
    }

    suspect_low = policy.suspect_score_ratio * policy.burn_score_threshold
    statuses: dict[int, tuple[str, str]] = {}
    quarantined_count = 0
    pinhole_count = 0
    suspect_count = 0
    for idx in active_indices:
        sample = ordered[idx]
        raw_score = weight_by_idx[idx][0]
        if raw_score >= policy.burn_score_threshold:
            statuses[idx] = (STATUS_BURN_QUARANTINED, "edge_burn_threshold_exceeded")
            quarantined_count += 1
        elif (
            abs(sample.z_cd) >= policy.pinhole_z_threshold
            or abs(sample.z_temp) >= policy.pinhole_z_threshold
        ):
            statuses[idx] = (STATUS_PINHOLE_DRIFT, "pinhole_dispersion_drift")
            pinhole_count += 1
        elif raw_score >= suspect_low:
            statuses[idx] = (STATUS_SUSPECT, "suspect_edge_burn_band")
            suspect_count += 1
        else:
            statuses[idx] = (STATUS_NORMAL, "within_plating_envelope")

    # Tuning candidates are active jigs not already confirmed out; suspect
    # disturbance is measured against this shared deterministic base set so
    # the ruling is independent of arrival order or shard chunking.
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        total_active_area = Decimal("0")
        cand_residual_weighted = Decimal("0")
        cand_area = Decimal("0")
        for idx in active_indices:
            sample = ordered[idx]
            area = Decimal(str(sample.cathode_area_dm2))
            total_active_area += area
            if statuses[idx][0] in (STATUS_NORMAL, STATUS_SUSPECT):
                cand_residual_weighted += area * Decimal(str(sample.target_offset_ratio))
                cand_area += area

        decisions: list[JigBurnDecision] = []
        intervene_now_count = 0
        for idx, sample in enumerate(ordered):
            if sample.is_masked:
                decisions.append(
                    JigBurnDecision(
                        tank_id=sample.tank_id,
                        shard_id=sample.shard_id,
                        jig_id=sample.jig_id,
                        sample_seq=sample.sample_seq,
                        raw_score=0.0,
                        risk_weight=0.0,
                        status=STATUS_MASKED,
                        reason="zero_contribution_masked",
                        sample_ts_ms=sample.sample_ts_ms,
                    )
                )
                continue

            raw_score, risk_weight = weight_by_idx[idx]
            status, reason = statuses[idx]
            area_share = (
                float(Decimal(str(sample.cathode_area_dm2)) / total_active_area)
                if total_active_area > 0
                else 0.0
            )
            intervention = INTERVENTION_NONE
            intervention_reason = REASON_NOT_SUSPECT
            disturbance = 0.0
            if status in (STATUS_BURN_QUARANTINED, STATUS_PINHOLE_DRIFT):
                intervention_reason = REASON_ALREADY_EXCLUDED
            elif status == STATUS_SUSPECT:
                disturbance_dec = compute_bus_disturbance(
                    sample.target_offset_ratio,
                    sample.cathode_area_dm2,
                    cand_residual_weighted,
                    cand_area,
                )
                disturbance = float(disturbance_dec)
                intervention, intervention_reason = decide_suspect_intervention(
                    raw_score, disturbance, policy
                )
                if intervention == INTERVENTION_INTERVENE_NOW:
                    intervene_now_count += 1

            decisions.append(
                JigBurnDecision(
                    tank_id=sample.tank_id,
                    shard_id=sample.shard_id,
                    jig_id=sample.jig_id,
                    sample_seq=sample.sample_seq,
                    raw_score=raw_score,
                    risk_weight=risk_weight,
                    status=status,
                    reason=reason,
                    sample_ts_ms=sample.sample_ts_ms,
                    area_share=area_share,
                    bus_disturbance=disturbance,
                    intervention=intervention,
                    intervention_reason=intervention_reason,
                )
            )

    max_score = max(active_scores) if active_scores else 0.0
    weight_sum = math.fsum(active_weights) if active_weights else 0.0

    return TankBurnReport(
        tank_id=batch.tank_id,
        rule_version=policy.rule_version,
        active_count=len(active_indices),
        quarantined_count=quarantined_count,
        pinhole_count=pinhole_count,
        max_raw_score=max_score,
        weight_sum=weight_sum,
        decisions=tuple(decisions),
        suspect_count=suspect_count,
        intervene_now_count=intervene_now_count,
    )


def tuning_exclusion_keys(report: TankBurnReport) -> frozenset[tuple[str, str, int, str, int]]:
    """Canonical keys of jigs that must exit this batch's rectifier tuning.

    The set covers confirmed burn-edge and pinhole jigs plus suspects ruled
    INTERVENTION_INTERVENE_NOW; it is a pure function of the deterministic
    tank report, so out-of-order arrivals and resumed runs exclude exactly
    the same jigs as the monolithic full-batch pass.
    """
    return frozenset(
        decision.canonical_key()
        for decision in report.decisions
        if decision.excluded_from_tuning
    )


class BurnEdgeArbiter:
    """Version-aware arbiter facade for burn-edge, pinhole, and suspect isolation."""

    def __init__(self, policy: BurnArbiterPolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> BurnArbiterPolicy:
        """Current active arbitration policy."""
        return self._policy

    def switch_policy(self, policy: BurnArbiterPolicy) -> None:
        """Propagate updated or rolled-back rule thresholds."""
        self._policy = policy

    def evaluate(
        self,
        batch: NormalizedTankBatch,
        summary: TankCellSummary,
    ) -> TankBurnReport:
        """Run deterministic burn-edge arbitration for one tank."""
        return evaluate_tank_burn_risk(batch, summary, self._policy)
