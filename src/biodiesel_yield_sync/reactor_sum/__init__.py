"""Public facade for deterministic multi-kettle FAME yield gradient reduction."""

from biodiesel_yield_sync.reactor_sum.contracts import (
    FEATURE_DIM,
    FIXED_POINT_SCALE,
    GradientAccumulator,
    ReactorSumError,
    ShardReductionReport,
)
from biodiesel_yield_sync.reactor_sum.service import (
    empty_accumulator,
    merge_accumulators,
    predict_fame_yield,
    reduce_kettle_shards,
    reduce_scaled_lots,
    summarize_reduction,
)

__all__ = [
    "FEATURE_DIM",
    "FIXED_POINT_SCALE",
    "GradientAccumulator",
    "ReactorSumError",
    "ShardReductionReport",
    "empty_accumulator",
    "merge_accumulators",
    "predict_fame_yield",
    "reduce_kettle_shards",
    "reduce_scaled_lots",
    "summarize_reduction",
]
