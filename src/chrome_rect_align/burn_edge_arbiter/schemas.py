"""Data contracts for hard-chrome workpiece edge-burn and pinhole arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

STATUS_MASKED = "MASKED"
STATUS_NORMAL = "NORMAL"
STATUS_SUSPECT = "SUSPECT"
STATUS_BURN_QUARANTINED = "BURN_QUARANTINED"
STATUS_PINHOLE_DRIFT = "PINHOLE_DRIFT"

INTERVENTION_NONE = "NONE"
INTERVENTION_INTERVENE_NOW = "INTERVENE_NOW"
INTERVENTION_DEFER_CONFIRM = "DEFER_CONFIRM"

REASON_NOT_SUSPECT = "not_suspect"
REASON_ALREADY_EXCLUDED = "already_excluded_from_tuning"
REASON_URGENT_SCORE = "imminent_burn_score_urgent"
REASON_LOW_DISTURBANCE = "low_bus_disturbance_preemptive"
REASON_DEFER_DISTURBANCE = "bus_disturbance_above_budget"


@dataclass(frozen=True)
class BurnArbiterPolicy:
    """Versioned burn-edge and pinhole drift thresholds.

    The suspect band covers raw scores in
    ``[suspect_score_ratio * burn_score_threshold, burn_score_threshold)``:
    a suspect jig is not yet confirmed, so the arbiter must decide whether to
    intervene immediately (pre-emptive tuning exclusion) or defer to the next
    confirmation window. ``urgent_score_ratio`` marks the score level above
    which waiting is never acceptable, and ``bus_disturbance_budget`` bounds
    the rectifier gradient shift (in target-offset-ratio units) that a
    pre-emptive isolation may cause on the shared bus.
    """

    rule_version: int
    burn_score_threshold: float = 3.2
    pinhole_z_threshold: float = 2.5
    temp_weight: float = 0.6
    offset_weight: float = 1.4
    logit_scale: float = 1.0
    suspect_score_ratio: float = 0.75
    urgent_score_ratio: float = 0.9
    bus_disturbance_budget: float = 0.5

    def __post_init__(self) -> None:
        if self.rule_version <= 0:
            raise ValueError("rule_version must be positive")
        if self.burn_score_threshold <= 0.0:
            raise ValueError("burn_score_threshold must be positive")
        if self.pinhole_z_threshold <= 0.0:
            raise ValueError("pinhole_z_threshold must be positive")
        if self.logit_scale <= 0.0:
            raise ValueError("logit_scale must be positive")
        if not (0.0 < self.suspect_score_ratio <= 1.0):
            raise ValueError("suspect_score_ratio must be in (0, 1]")
        if not (self.suspect_score_ratio <= self.urgent_score_ratio <= 1.0):
            raise ValueError("urgent_score_ratio must be in [suspect_score_ratio, 1]")
        if self.bus_disturbance_budget <= 0.0:
            raise ValueError("bus_disturbance_budget must be positive")


@dataclass(frozen=True)
class JigBurnDecision:
    """Risk weight, quarantine verdict, and intervention ruling for one jig.

    ``intervention`` is ``NONE`` for non-suspect jigs, ``INTERVENE_NOW`` when
    the suspect must be isolated from this batch's tuning immediately, and
    ``DEFER_CONFIRM`` when isolation is postponed to the confirmation window.
    ``area_share`` is the jig cathode area over the tank total active area and
    ``bus_disturbance`` is the exact area-weighted gradient shift that
    pre-emptive isolation of this jig would cause; both quantify the ruling
    basis carried by ``intervention_reason``.
    """

    tank_id: str
    shard_id: str
    jig_id: str
    sample_seq: int
    raw_score: float
    risk_weight: float
    status: str
    reason: str
    sample_ts_ms: int = 0
    area_share: float = 0.0
    bus_disturbance: float = 0.0
    intervention: str = INTERVENTION_NONE
    intervention_reason: str = REASON_NOT_SUSPECT

    def canonical_key(self) -> tuple[str, str, int, str, int]:
        """Deterministic key matching anode_jig_loader ordering."""
        return (
            self.tank_id,
            self.shard_id,
            self.sample_ts_ms,
            self.jig_id,
            self.sample_seq,
        )

    @property
    def excluded_from_tuning(self) -> bool:
        """True when this jig must not contribute to this batch's tuning."""
        return (
            self.status in (STATUS_BURN_QUARANTINED, STATUS_PINHOLE_DRIFT)
            or self.intervention == INTERVENTION_INTERVENE_NOW
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize jig burn verdict to JSON-safe dict."""
        return {
            "tank_id": self.tank_id,
            "shard_id": self.shard_id,
            "jig_id": self.jig_id,
            "sample_seq": self.sample_seq,
            "sample_ts_ms": self.sample_ts_ms,
            "raw_score": self.raw_score,
            "risk_weight": self.risk_weight,
            "status": self.status,
            "reason": self.reason,
            "area_share": self.area_share,
            "bus_disturbance": self.bus_disturbance,
            "intervention": self.intervention,
            "intervention_reason": self.intervention_reason,
            "excluded_from_tuning": self.excluded_from_tuning,
        }


@dataclass(frozen=True)
class TankBurnReport:
    """Aggregated burn-edge arbitration report for a plating tank."""

    tank_id: str
    rule_version: int
    active_count: int
    quarantined_count: int
    pinhole_count: int
    max_raw_score: float
    weight_sum: float
    decisions: tuple[JigBurnDecision, ...]
    suspect_count: int = 0
    intervene_now_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize tank burn report to JSON-safe dict."""
        return {
            "tank_id": self.tank_id,
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "quarantined_count": self.quarantined_count,
            "pinhole_count": self.pinhole_count,
            "suspect_count": self.suspect_count,
            "intervene_now_count": self.intervene_now_count,
            "max_raw_score": self.max_raw_score,
            "weight_sum": self.weight_sum,
            "quarantined_jigs": [
                d.jig_id for d in self.decisions if d.status == STATUS_BURN_QUARANTINED
            ],
            "pinhole_jigs": [
                d.jig_id for d in self.decisions if d.status == STATUS_PINHOLE_DRIFT
            ],
            "suspect_jigs": [
                d.jig_id for d in self.decisions if d.status == STATUS_SUSPECT
            ],
            "tuning_excluded_jigs": [
                d.jig_id for d in self.decisions if d.excluded_from_tuning
            ],
            "interventions": [
                {
                    "jig_id": d.jig_id,
                    "intervention": d.intervention,
                    "intervention_reason": d.intervention_reason,
                    "raw_score": d.raw_score,
                    "area_share": d.area_share,
                    "bus_disturbance": d.bus_disturbance,
                }
                for d in self.decisions
                if d.status == STATUS_SUSPECT
            ],
        }
