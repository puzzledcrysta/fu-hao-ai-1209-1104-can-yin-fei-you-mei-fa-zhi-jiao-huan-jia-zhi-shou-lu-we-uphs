"""Contracts for associative fixed-point multi-kettle FAME yield gradient accumulators."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

FEATURE_DIM: int = 6
FIXED_POINT_SCALE: int = 10**12


class ReactorSumError(ValueError):
    """Raised when gradient reduction encounters dimension or profile-version mismatches."""


@dataclass(frozen=True)
class GradientAccumulator:
    """Exact fixed-point accumulator invariant across batch slicing, shuffling, and sharding."""

    profile_version: str
    grad_ticks: tuple[int, ...]
    bias_grad_tick: int
    sq_error_tick: int
    volume_tick: int
    active_lot_count: int
    canonical_lot_keys: tuple[tuple[str, str, int], ...]

    def total_volume_l(self) -> float:
        return self.volume_tick / FIXED_POINT_SCALE

    def mean_gradients(self) -> tuple[float, ...]:
        if self.volume_tick <= 0:
            return tuple(0.0 for _ in self.grad_ticks)
        return tuple(tick / self.volume_tick for tick in self.grad_ticks)

    def mean_bias_gradient(self) -> float:
        if self.volume_tick <= 0:
            return 0.0
        return self.bias_grad_tick / self.volume_tick

    def weighted_rmse(self) -> float:
        if self.volume_tick <= 0 or self.sq_error_tick <= 0:
            return 0.0
        return math.sqrt(self.sq_error_tick / self.volume_tick)

    def grad_l2_norm(self) -> float:
        grads = self.mean_gradients() + (self.mean_bias_gradient(),)
        return math.sqrt(math.fsum(g * g for g in grads))

    def deterministic_digest(self) -> str:
        payload = (
            f"{self.profile_version}|{self.active_lot_count}|{self.volume_tick}|"
            f"{self.bias_grad_tick}|{self.sq_error_tick}|"
            + ",".join(str(t) for t in self.grad_ticks)
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class ShardReductionReport:
    """Serializable summary of a deterministic multi-kettle reduction pass."""

    profile_version: str
    shard_count: int
    active_lot_count: int
    total_volume_l: float
    mean_gradients: tuple[float, ...]
    mean_bias_gradient: float
    weighted_rmse: float
    grad_l2_norm: float
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_version": self.profile_version,
            "shard_count": self.shard_count,
            "active_lot_count": self.active_lot_count,
            "total_volume_l": round(self.total_volume_l, 6),
            "mean_gradients": [round(g, 9) for g in self.mean_gradients],
            "mean_bias_gradient": round(self.mean_bias_gradient, 9),
            "weighted_rmse": round(self.weighted_rmse, 6),
            "grad_l2_norm": round(self.grad_l2_norm, 9),
            "digest": self.digest,
        }
