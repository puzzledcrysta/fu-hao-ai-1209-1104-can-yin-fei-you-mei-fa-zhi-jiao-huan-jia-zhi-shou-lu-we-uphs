"""Feedstock lot slicing, reactor kettle sharding, void masking, and window cutoff."""

from __future__ import annotations

import math
import random
from typing import Any, Iterable, Mapping, Sequence

from biodiesel_yield_sync.lipid_batch.contracts import (
    BatchSlice,
    FeedstockLot,
    KettleShard,
    LipidBatchError,
    WindowSummary,
)

DEFAULT_KETTLE_IDS: tuple[str, ...] = ("KTL-01", "KTL-02", "KTL-03", "KTL-04", "KTL-05", "KTL-06")


def validate_lot_structure(lot: FeedstockLot) -> None:
    """Verify structural integrity while allowing masked void slots to pass untouched."""
    if lot.is_void_slot:
        return
    if not lot.kettle_id or not lot.feed_lot:
        raise LipidBatchError("kettle_id and feed_lot must be non-empty reactor identifiers")
    if lot.batch_ts < 0:
        raise LipidBatchError(f"batch_ts must be non-negative for lot {lot.feed_lot}")


def parse_feedstock_lots(
    records: Iterable[FeedstockLot | Mapping[str, Any]],
) -> tuple[FeedstockLot, ...]:
    """Convert mapping payloads into validated FeedstockLot tuples."""
    parsed: list[FeedstockLot] = []
    for item in records:
        lot = item if isinstance(item, FeedstockLot) else FeedstockLot.from_dict(item)
        validate_lot_structure(lot)
        parsed.append(lot)
    return tuple(parsed)


def filter_window_and_mask(
    lots: Sequence[FeedstockLot],
    cutoff_ts: int | None = None,
    min_ts: int | None = None,
) -> tuple[tuple[FeedstockLot, ...], WindowSummary]:
    """Filter out void padding slots and out-of-window timestamps deterministically."""
    if cutoff_ts is not None and min_ts is not None and min_ts > cutoff_ts:
        raise LipidBatchError(f"min_ts ({min_ts}) cannot exceed cutoff_ts ({cutoff_ts})")
    accepted: list[FeedstockLot] = []
    void_masked = future_trimmed = stale_trimmed = 0
    for lot in lots:
        validate_lot_structure(lot)
        if lot.is_void_slot:
            void_masked += 1
        elif cutoff_ts is not None and lot.batch_ts > cutoff_ts:
            future_trimmed += 1
        elif min_ts is not None and lot.batch_ts < min_ts:
            stale_trimmed += 1
        else:
            accepted.append(lot)
    return tuple(accepted), WindowSummary(
        len(lots), len(accepted), void_masked, future_trimmed, stale_trimmed, cutoff_ts
    )


def pad_to_micro_multiple(
    lots: Sequence[FeedstockLot],
    micro_size: int,
    template_ts: int = 0,
) -> tuple[FeedstockLot, ...]:
    """Pad a lot sequence to an exact multiple of micro_size using masked void slots."""
    if micro_size <= 0:
        raise LipidBatchError(f"micro_size must be positive, got {micro_size}")
    if not lots or len(lots) % micro_size == 0:
        return tuple(lots)
    pad_needed = micro_size - (len(lots) % micro_size)
    padded = list(lots)
    for idx in range(pad_needed):
        padded.append(
            FeedstockLot(
                "VOID-PAD", f"VOID-SLOT-{idx:04d}", 88.5, 19.5, 45.0,
                950000.0, 140.0, 8800.0, 12.0, 9999.0, True, template_ts,
            )
        )
    return tuple(padded)


def slice_micro_batches(
    lots: Sequence[FeedstockLot],
    micro_size: int,
    cutoff_ts: int | None = None,
    min_ts: int | None = None,
    pad_tail: bool = False,
) -> tuple[BatchSlice, ...]:
    """Slice lots into micro-batches while preserving explicit void-slot accounting."""
    if micro_size <= 0:
        raise LipidBatchError(f"micro_size must be positive, got {micro_size}")
    eligible: list[FeedstockLot] = []
    for lot in lots:
        validate_lot_structure(lot)
        if not lot.is_void_slot:
            if (cutoff_ts is not None and lot.batch_ts > cutoff_ts) or (min_ts is not None and lot.batch_ts < min_ts):
                continue
        eligible.append(lot)
    if not eligible:
        return ()

    prepared = pad_to_micro_multiple(eligible, micro_size, template_ts=cutoff_ts or 0) if pad_tail else tuple(eligible)
    slices: list[BatchSlice] = []
    for s_idx, offset in enumerate(range(0, len(prepared), micro_size)):
        chunk = prepared[offset : offset + micro_size]
        active_kettles = tuple(sorted({item.kettle_id for item in chunk if not item.is_void_slot}))
        active_cnt = sum(1 for item in chunk if not item.is_void_slot)
        slices.append(BatchSlice(s_idx, tuple(chunk), active_cnt, len(chunk) - active_cnt, active_kettles, cutoff_ts))
    return tuple(slices)


def shard_by_kettle(
    lots: Sequence[FeedstockLot],
    cutoff_ts: int | None = None,
    min_ts: int | None = None,
) -> tuple[KettleShard, ...]:
    """Partition lots into reactor-local shards sorted by kettle_id and canonical lot key."""
    grouped: dict[str, list[FeedstockLot]] = {}
    void_counts: dict[str, int] = {}
    for lot in lots:
        validate_lot_structure(lot)
        if lot.is_void_slot:
            bucket = lot.kettle_id or "VOID-PAD"
            void_counts[bucket] = void_counts.get(bucket, 0) + 1
            continue
        if (cutoff_ts is not None and lot.batch_ts > cutoff_ts) or (min_ts is not None and lot.batch_ts < min_ts):
            continue
        grouped.setdefault(lot.kettle_id, []).append(lot)

    shards: list[KettleShard] = []
    for kettle_id in sorted(grouped):
        ordered = tuple(sorted(grouped[kettle_id], key=lambda item: item.canonical_key()))
        vol_sum = math.fsum(
            item.lot_volume_l for item in ordered if math.isfinite(item.lot_volume_l) and item.lot_volume_l > 0.0
        )
        shards.append(KettleShard(kettle_id, ordered, len(ordered), void_counts.get(kettle_id, 0), vol_sum))
    return tuple(shards)


def build_synthetic_feedstock(
    count: int,
    seed: int = 42,
    base_ts: int = 1735689600,
    void_ratio: float = 0.08,
    high_ffa_ratio: float = 0.06,
    water_offset_ppm: float = 0.0,
) -> tuple[FeedstockLot, ...]:
    """Generate realistic waste cooking oil enzymatic transesterification micro-batch lots."""
    if count < 0:
        raise LipidBatchError(f"count must be non-negative, got {count}")
    rng = random.Random(seed)
    lots: list[FeedstockLot] = []
    for idx in range(count):
        kettle = DEFAULT_KETTLE_IDS[idx % len(DEFAULT_KETTLE_IDS)]
        ts = base_ts + idx * 90
        if rng.random() < void_ratio:
            lots.append(
                FeedstockLot(
                    kettle, f"WCO-VOID-{idx:05d}", 77.0, 16.0, 30.0,
                    water_offset_ppm + 500000.0, 110.0, 5000.0, 5.0, 4000.0, True, ts,
                )
            )
            continue
        high_acid = rng.random() < high_ffa_ratio
        ffa = round(rng.uniform(9.0, 17.5) if high_acid else rng.uniform(1.2, 7.6), 3)
        water_base = rng.uniform(1800.0, 5200.0) if high_acid else rng.uniform(220.0, 1450.0)
        methanol = round(rng.uniform(3.2, 6.4), 3)
        lipase = round(rng.uniform(1.8, 5.2), 3)
        temp_c = round(rng.uniform(36.0, 48.0), 2)
        rpm = round(rng.uniform(240.0, 520.0), 1)
        volume_l = round(rng.uniform(180.0, 620.0), 2)
        raw_yield = (
            86.2 - 0.72 * (ffa - 4.0) + 1.35 * (methanol - 4.5) + 1.80 * (lipase - 3.2)
            - 0.0022 * (water_base - 800.0) - 0.24 * abs(temp_c - 42.0) + 0.009 * (rpm - 380.0)
            + rng.gauss(0.0, 0.45)
        )
        fame_yield = round(max(42.0, min(98.5, raw_yield)), 3)
        lots.append(
            FeedstockLot(
                kettle, f"WCO-{idx:05d}", ffa, methanol, lipase,
                round(water_offset_ppm + water_base, 3), temp_c, rpm, fame_yield, volume_l, False, ts,
            )
        )
    return tuple(lots)
