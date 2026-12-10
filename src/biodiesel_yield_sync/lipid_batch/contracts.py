"""Data contracts for enzymatic transesterification feedstock micro-batches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

FEATURE_NAMES: tuple[str, ...] = (
    "free_fatty_acid_pct",
    "methanol_molar_ratio",
    "lipase_dosage_wt",
    "water_content_ppm",
    "reactor_temp_c",
    "agitation_rpm",
)


class LipidBatchError(ValueError):
    """Raised when an incoming reactor feedstock batch violates structural contracts."""


@dataclass(frozen=True)
class FeedstockLot:
    """Single waste cooking oil enzymatic transesterification reactor sample."""

    kettle_id: str
    feed_lot: str
    free_fatty_acid_pct: float
    methanol_molar_ratio: float
    lipase_dosage_wt: float
    water_content_ppm: float
    reactor_temp_c: float
    agitation_rpm: float
    fame_yield_pct: float
    lot_volume_l: float
    is_void_slot: bool = False
    batch_ts: int = 0

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.kettle_id, self.feed_lot, self.batch_ts)

    def feature_tuple(self) -> tuple[float, ...]:
        return (
            self.free_fatty_acid_pct,
            self.methanol_molar_ratio,
            self.lipase_dosage_wt,
            self.water_content_ppm,
            self.reactor_temp_c,
            self.agitation_rpm,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FeedstockLot:
        try:
            return cls(
                kettle_id=str(payload["kettle_id"]).strip(),
                feed_lot=str(payload["feed_lot"]).strip(),
                free_fatty_acid_pct=float(payload["free_fatty_acid_pct"]),
                methanol_molar_ratio=float(payload["methanol_molar_ratio"]),
                lipase_dosage_wt=float(payload["lipase_dosage_wt"]),
                water_content_ppm=float(payload["water_content_ppm"]),
                reactor_temp_c=float(payload["reactor_temp_c"]),
                agitation_rpm=float(payload["agitation_rpm"]),
                fame_yield_pct=float(payload["fame_yield_pct"]),
                lot_volume_l=float(payload["lot_volume_l"]),
                is_void_slot=bool(payload.get("is_void_slot", False)),
                batch_ts=int(payload.get("batch_ts", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise LipidBatchError(f"Invalid feedstock lot payload: {exc}") from exc


@dataclass(frozen=True)
class WindowSummary:
    """Accounting summary for void-slot masking and time-window cutoff filtering."""

    total_received: int
    accepted_count: int
    void_masked_count: int
    future_trimmed_count: int
    stale_trimmed_count: int
    cutoff_ts: int | None


@dataclass(frozen=True)
class BatchSlice:
    """Fixed-size micro-batch slice produced for incremental gradient accumulation."""

    slice_index: int
    lots: tuple[FeedstockLot, ...]
    active_count: int
    void_count: int
    kettle_ids: tuple[str, ...]
    cutoff_ts: int | None


@dataclass(frozen=True)
class KettleShard:
    """Reactor-local shard grouping lots by kettle_id in canonical lot order."""

    kettle_id: str
    lots: tuple[FeedstockLot, ...]
    active_count: int
    void_count: int
    total_volume_l: float
