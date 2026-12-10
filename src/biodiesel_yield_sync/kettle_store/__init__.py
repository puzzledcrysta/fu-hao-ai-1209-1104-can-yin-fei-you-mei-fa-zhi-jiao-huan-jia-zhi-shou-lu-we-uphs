"""Public facade for SQLite WAL persistence, optimistic locking, and rollback."""

from biodiesel_yield_sync.kettle_store.contracts import (
    CommitRecord,
    EnzymeProfile,
    FameCheckpoint,
    IsolatedLotRecord,
    KettleStoreError,
    OptimisticLockConflictError,
    ProfileVersionMismatchError,
    RevisionNotFoundError,
    RollbackOutcome,
)
from biodiesel_yield_sync.kettle_store.service import (
    DEFAULT_FEATURE_CENTERS,
    DEFAULT_FEATURE_SCALES,
    DEFAULT_INITIAL_BIAS,
    DEFAULT_INITIAL_WEIGHTS,
    KettleStore,
)

__all__ = [
    "CommitRecord",
    "DEFAULT_FEATURE_CENTERS",
    "DEFAULT_FEATURE_SCALES",
    "DEFAULT_INITIAL_BIAS",
    "DEFAULT_INITIAL_WEIGHTS",
    "EnzymeProfile",
    "FameCheckpoint",
    "IsolatedLotRecord",
    "KettleStore",
    "KettleStoreError",
    "OptimisticLockConflictError",
    "ProfileVersionMismatchError",
    "RevisionNotFoundError",
    "RollbackOutcome",
]
