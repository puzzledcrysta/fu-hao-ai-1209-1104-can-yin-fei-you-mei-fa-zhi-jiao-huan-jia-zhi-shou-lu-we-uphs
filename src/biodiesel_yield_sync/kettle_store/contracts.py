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
