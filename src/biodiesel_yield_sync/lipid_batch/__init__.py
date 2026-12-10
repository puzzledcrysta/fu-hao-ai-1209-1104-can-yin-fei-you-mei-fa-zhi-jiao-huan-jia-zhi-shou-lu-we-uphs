"""Public facade for waste cooking oil feedstock batch ingestion and sharding."""

from biodiesel_yield_sync.lipid_batch.contracts import (
    FEATURE_NAMES,
    BatchSlice,
    FeedstockLot,
    KettleShard,
    LipidBatchError,
    WindowSummary,
)
from biodiesel_yield_sync.lipid_batch.service import (
    build_synthetic_feedstock,
    filter_window_and_mask,
    pad_to_micro_multiple,
    parse_feedstock_lots,
    shard_by_kettle,
    slice_micro_batches,
    validate_lot_structure,
)

__all__ = [
    "FEATURE_NAMES",
    "BatchSlice",
    "FeedstockLot",
    "KettleShard",
    "LipidBatchError",
    "WindowSummary",
    "build_synthetic_feedstock",
    "filter_window_and_mask",
    "pad_to_micro_multiple",
    "parse_feedstock_lots",
    "shard_by_kettle",
    "slice_micro_batches",
    "validate_lot_structure",
]
