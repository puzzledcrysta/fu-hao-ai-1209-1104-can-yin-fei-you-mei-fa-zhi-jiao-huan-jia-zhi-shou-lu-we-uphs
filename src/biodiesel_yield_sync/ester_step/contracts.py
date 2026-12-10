"""Contracts for enzymatic yield model parameter updates and step scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from biodiesel_yield_sync.kettle_store.contracts import FameCheckpoint


class EsterStepError(ValueError):
    """Raised when an esterification parameter update violates step invariants."""


@dataclass(frozen=True)
class StepConfig:
    """Hyperparameters governing lipase-decay learning rate and L2 gradient clipping."""

    base_lr: float = 0.045
    grad_clip_norm: float = 6.0
    l2_reg: float = 0.001
    min_lr: float = 0.004
    max_weight_abs: float = 25.0

    def validate(self) -> None:
        if self.base_lr <= 0.0:
            raise EsterStepError("base_lr must be strictly positive")
        if self.min_lr <= 0.0 or self.min_lr > self.base_lr:
            raise EsterStepError("Require 0 < min_lr <= base_lr")
        if self.grad_clip_norm <= 0.0:
            raise EsterStepError("grad_clip_norm must be strictly positive")
        if self.l2_reg < 0.0:
            raise EsterStepError("l2_reg must be non-negative")
        if self.max_weight_abs <= 0.0:
            raise EsterStepError("max_weight_abs must be strictly positive")


@dataclass(frozen=True)
class StepOutcome:
    """Structured telemetry for a persisted or replayed FAME regression step."""

    revision: int
    previous_revision: int
    profile_version: str
    idempotency_key: str
    idempotent_replay: bool
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    accepted_lots: int
    accepted_volume_l: float
    checkpoint: FameCheckpoint

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "previous_revision": self.previous_revision,
            "profile_version": self.profile_version,
            "idempotency_key": self.idempotency_key,
            "idempotent_replay": self.idempotent_replay,
            "effective_lr": round(self.effective_lr, 8),
            "raw_grad_norm": round(self.raw_grad_norm, 8),
            "clipped_grad_norm": round(self.clipped_grad_norm, 8),
            "was_clipped": self.was_clipped,
            "accepted_lots": self.accepted_lots,
            "accepted_volume_l": round(self.accepted_volume_l, 4),
            "checkpoint": self.checkpoint.to_dict(),
        }
