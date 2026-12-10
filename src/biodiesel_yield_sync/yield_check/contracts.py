"""Contracts for FAME yield pre/post reconciliation and rollback watermark verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class YieldCheckError(ValueError):
    """Raised when yield reconciliation receives incompatible checkpoints or vectors."""


@dataclass(frozen=True)
class ReconcilePolicy:
    """Thresholds controlling anomalous batch hold during FAME yield reconciliation."""

    max_rmse_regression_pct: float = 0.75
    max_isolated_ratio: float = 0.45
    max_abs_drift_pct: float = 8.0

    def validate(self) -> None:
        if self.max_rmse_regression_pct < 0.0 or not (0.0 < self.max_isolated_ratio <= 1.0) or self.max_abs_drift_pct <= 0.0:
            raise YieldCheckError("Invalid reconciliation policy thresholds")


@dataclass(frozen=True)
class BatchReconciliation:
    """Pre-batch vs post-batch FAME yield alignment digest and hold recommendation."""

    batch_id: str
    profile_version: str
    pre_revision: int
    post_revision: int
    evaluated_lots: int
    pre_mae: float
    post_mae: float
    pre_rmse: float
    post_rmse: float
    rmse_delta: float
    max_abs_residual: float
    isolated_count: int
    hold_recommended: bool
    hold_reason: str
    reconcile_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("pre_mae", "post_mae", "pre_rmse", "post_rmse", "rmse_delta", "max_abs_residual"):
            data[key] = round(float(data[key]), 6)
        return data


@dataclass(frozen=True)
class WatermarkAudit:
    """Consistency audit between active checkpoint, commit ledger, and rollback isolations."""

    active_revision: int
    active_profile_version: str
    checkpoint_total_lots: int
    ledger_committed_lots: int
    rolled_back_commits: int
    isolated_lot_count: int
    watermark_consistent: bool
    audit_notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["audit_notes"] = list(self.audit_notes)
        return data


@dataclass(frozen=True)
class ReleaseVerdict:
    """Order-invariant batch release decision derived from reduction, gate, and reconciliation."""

    batch_id: str
    profile_version: str
    revision: int
    decision: str  # released / held
    reason_codes: tuple[str, ...]
    accepted_lots: int
    downweighted_lots: int
    isolated_lots: int
    grad_digest: str
    reconcile_digest: str
    verdict_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reason_codes"] = list(self.reason_codes)
        return data
