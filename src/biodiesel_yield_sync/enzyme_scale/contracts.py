"""Contracts for shift-invariant feedstock normalization and enzyme profile binding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class EnzymeScaleError(ValueError):
    """Raised when feature scaling encounters incompatible profiles or empty calibrations."""


@dataclass(frozen=True)
class ScaledFeedstockVector:
    """Normalized feedstock feature vector pinned to a specific enzyme profile version."""

    kettle_id: str
    feed_lot: str
    batch_ts: int
    profile_version: str
    scaled_features: tuple[float, ...]
    fame_yield_pct: float
    lot_volume_l: float
    raw_ffa_pct: float
    raw_water_ppm: float

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.kettle_id, self.feed_lot, self.batch_ts)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["scaled_features"] = list(self.scaled_features)
        return data


@dataclass(frozen=True)
class FeatureMoments:
    """Shift-invariant descriptive statistics computed for a single reactor feedstock metric."""

    feature_name: str
    count: int
    mean: float
    variance: float
    std_dev: float
    anchor_offset: float
    zero_variance_guarded: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScalingDiagnostics:
    """Per-batch scaling telemetry counting filtered void slots, sentinels, and clamped values."""

    profile_version: str
    total_input: int
    scaled_count: int
    void_skipped: int
    sentinel_filtered: int
    range_filtered: int
    clamped_features: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
