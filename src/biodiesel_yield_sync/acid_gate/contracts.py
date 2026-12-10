"""Contracts for high-FFA outlier down-weighting and poisoned kettle quarantine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from biodiesel_yield_sync.kettle_store.contracts import IsolatedLotRecord


class AcidGateError(ValueError):
    """Raised when acid-gate policy thresholds are misconfigured."""


@dataclass(frozen=True)
class AcidGatePolicy:
    """Safety envelope thresholds for waste cooking oil enzymatic transesterification."""

    soft_ffa_pct: float = 8.0
    hard_ffa_pct: float = 14.5
    soft_water_ppm: float = 2200.0
    hard_water_ppm: float = 4500.0
    max_residual_pct: float = 18.0
    min_tail_weight: float = 0.25
    kettle_quorum_isolate_ratio: float = 0.60
    min_kettle_quorum_lots: int = 3

    def validate(self) -> None:
        if not (0.0 < self.soft_ffa_pct < self.hard_ffa_pct):
            raise AcidGateError("Require 0 < soft_ffa_pct < hard_ffa_pct")
        if not (0.0 < self.soft_water_ppm < self.hard_water_ppm):
            raise AcidGateError("Require 0 < soft_water_ppm < hard_water_ppm")
        if not (0.0 < self.min_tail_weight <= 1.0) or self.max_residual_pct <= 0.0:
            raise AcidGateError("Invalid min_tail_weight or max_residual_pct")


@dataclass(frozen=True)
class LotGateDecision:
    """Per-lot acid and hydrolysis gate verdict."""

    canonical_key: tuple[str, str, int]
    kettle_id: str
    feed_lot: str
    action: str
    weight_factor: float
    reason_code: str
    ffa_pct: float
    water_ppm: float
    abs_residual: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "kettle_id": self.kettle_id,
            "feed_lot": self.feed_lot,
            "action": self.action,
            "weight_factor": round(self.weight_factor, 6),
            "reason_code": self.reason_code,
            "ffa_pct": round(self.ffa_pct, 3),
            "water_ppm": round(self.water_ppm, 3),
            "abs_residual": round(self.abs_residual, 4),
        }


@dataclass(frozen=True)
class KettleGateSummary:
    """Per-kettle aggregation of accepted, attenuated, and quarantined feedstock lots."""

    kettle_id: str
    total_lots: int
    accepted_count: int
    downweighted_count: int
    isolated_count: int
    kettle_quarantined: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateArbitrationResult:
    """Full acid-gate arbitration outcome ready for gradient reduction and persistence."""

    profile_version: str
    decisions: tuple[LotGateDecision, ...]
    lot_weight_map: dict[tuple[str, str, int], float]
    kettle_summaries: tuple[KettleGateSummary, ...]
    isolated_records: tuple[IsolatedLotRecord, ...]
    accepted_count: int
    downweighted_count: int
    isolated_count: int
    requires_batch_hold: bool
