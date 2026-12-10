"""Contracts and exception types for SQLite WAL enzyme-profile and checkpoint storage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class KettleStoreError(RuntimeError):
    """Base error for reactor persistence and version-control failures."""


class OptimisticLockConflictError(KettleStoreError):
    """Raised when a batch commit presents a stale expected checkpoint revision."""


class ProfileVersionMismatchError(KettleStoreError):
    """Raised when a gradient update targets an inactive enzyme profile version."""


class RevisionNotFoundError(KettleStoreError):
    """Raised when rollback requests a checkpoint revision that does not exist."""


@dataclass(frozen=True)
class EnzymeProfile:
    """Versioned enzymatic scaling profile pinned in SQLite WAL."""

    profile_version: str
    enzyme_lot_code: str
    feature_centers: tuple[float, ...]
    feature_scales: tuple[float, ...]
    activity_decay: float
    is_active: bool
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["feature_centers"] = list(self.feature_centers)
        data["feature_scales"] = list(self.feature_scales)
        return data


@dataclass(frozen=True)
class FameCheckpoint:
    """Persisted FAME yield regression model parameters at a specific revision."""

    revision: int
    profile_version: str
    weights: tuple[float, ...]
    bias: float
    total_lots: int
    total_volume_l: float
    step_count: int
    digest: str
    is_active: bool
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class CommitRecord:
    """Idempotent ledger entry for each micro-batch parameter commit."""

    idempotency_key: str
    batch_id: str
    profile_version: str
    base_revision: int
    new_revision: int
    lot_count: int
    accepted_volume_l: float
    grad_norm: float
    status: str
    committed_at: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IsolatedLotRecord:
    """Quarantine record for high-FFA, hydrolyzed, or rolled-back reactor lots."""

    isolation_id: str
    kettle_id: str
    feed_lot: str
    profile_version: str
    reason_code: str
    ffa_pct: float
    water_ppm: float
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackOutcome:
    """Structured result emitted after rolling back checkpoints and quarantining commits."""

    target_revision: int
    previous_revision: int
    invalidated_commits: int
    quarantined_count: int
    active_checkpoint: FameCheckpoint


@dataclass(frozen=True)
class BatchHoldRecord:
    """Persisted reconciliation hold that survives the online model switch that motivated it."""

    hold_id: str
    batch_id: str
    idempotency_key: str
    profile_version: str
    checkpoint_revision: int
    hold_reason: str
    reconcile_digest: str
    status: str  # open / released / superseded
    created_at: int
    resolved_at: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetestTicket:
    """Pending or adjudicated re-test registration for a quarantined reactor feed lot."""

    ticket_id: str
    kettle_id: str
    feed_lot: str
    batch_ts: int
    profile_version: str
    registered_revision: int
    reason_code: str
    status: str  # pending / reusable / rework_required
    verdict_basis: str
    adjudicated_revision: int | None
    created_at: int
    adjudicated_at: int | None

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.kettle_id, self.feed_lot, self.batch_ts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReconcileSnapshot:
    """Point-in-time, single-version view of the store used by every reconciliation read."""

    active_revision: int
    active_profile_version: str
    active_checkpoint: FameCheckpoint
    effective_commits: tuple[CommitRecord, ...]
    rolled_back_commits: tuple[CommitRecord, ...]
    isolated_lots: tuple[IsolatedLotRecord, ...]
    open_holds: tuple[BatchHoldRecord, ...]
    superseded_holds: tuple[BatchHoldRecord, ...]
    pending_retest_tickets: tuple[RetestTicket, ...]
    captured_at: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_revision": self.active_revision,
            "active_profile_version": self.active_profile_version,
            "effective_commits": [c.to_dict() for c in self.effective_commits],
            "rolled_back_commits": [c.to_dict() for c in self.rolled_back_commits],
            "isolated_lots": [r.to_dict() for r in self.isolated_lots],
            "open_holds": [h.to_dict() for h in self.open_holds],
            "superseded_holds": [h.to_dict() for h in self.superseded_holds],
            "pending_retest_tickets": [t.to_dict() for t in self.pending_retest_tickets],
            "captured_at": self.captured_at,
        }
