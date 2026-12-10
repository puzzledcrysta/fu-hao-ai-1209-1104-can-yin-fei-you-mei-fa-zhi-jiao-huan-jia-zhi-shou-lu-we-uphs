"""Deterministic fixed-point multi-kettle FAME yield gradient reduction engine."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Mapping, Sequence

from biodiesel_yield_sync.enzyme_scale.contracts import ScaledFeedstockVector
from biodiesel_yield_sync.reactor_sum.contracts import (
    FEATURE_DIM,
    FIXED_POINT_SCALE,
    GradientAccumulator,
    ReactorSumError,
    ShardReductionReport,
)

_SCALE_DEC = Decimal(FIXED_POINT_SCALE)
_TWO_DEC = Decimal(2)


def _quantize_tick(value: Decimal) -> int:
    return int((value * _SCALE_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))


def empty_accumulator(profile_version: str) -> GradientAccumulator:
    """Create a neutral identity accumulator bound to a specific enzyme profile version."""
    if not profile_version:
        raise ReactorSumError("profile_version must be non-empty")
    return GradientAccumulator(
        profile_version=profile_version,
        grad_ticks=tuple(0 for _ in range(FEATURE_DIM)),
        bias_grad_tick=0,
        sq_error_tick=0,
        volume_tick=0,
        active_lot_count=0,
        canonical_lot_keys=(),
    )


def predict_fame_yield(
    scaled_features: Sequence[float],
    weights: Sequence[float],
    bias: float,
) -> float:
    """Compute FAME yield percentage estimate from normalized feedstock features."""
    if len(scaled_features) != len(weights):
        raise ReactorSumError(
            f"Feature length {len(scaled_features)} does not match weight length {len(weights)}"
        )
    terms = [float(bias)] + [float(w) * float(x) for w, x in zip(weights, scaled_features)]
    return math.fsum(terms)


def reduce_scaled_lots(
    vectors: Sequence[ScaledFeedstockVector],
    weights: Sequence[float],
    bias: float,
    profile_version: str | None = None,
    lot_weights: Mapping[tuple[str, str, int], float] | None = None,
) -> GradientAccumulator:
    """Reduce normalized feedstock vectors into an order-invariant fixed-point accumulator."""
    if len(weights) != FEATURE_DIM:
        raise ReactorSumError(f"Expected {FEATURE_DIM} weights, received {len(weights)}")

    if not vectors:
        if not profile_version:
            raise ReactorSumError("profile_version is required when reducing an empty vector list")
        return empty_accumulator(profile_version)

    pinned_version = profile_version or vectors[0].profile_version
    for vec in vectors:
        if vec.profile_version != pinned_version:
            raise ReactorSumError(
                f"Mixed profile versions inside reduction: expected '{pinned_version}', got '{vec.profile_version}'"
            )
        if len(vec.scaled_features) != FEATURE_DIM:
            raise ReactorSumError(
                f"Lot {vec.feed_lot} has {len(vec.scaled_features)} features, expected {FEATURE_DIM}"
            )

    ordered = sorted(vectors, key=lambda item: item.canonical_key())
    grad_ticks = [0] * FEATURE_DIM
    bias_tick = 0
    sq_err_tick = 0
    vol_tick = 0
    active_count = 0
    used_keys: list[tuple[str, str, int]] = []

    with localcontext() as ctx:
        ctx.prec = 34
        d_weights = [Decimal(str(w)) for w in weights]
        d_bias = Decimal(str(bias))

        for vec in ordered:
            key = vec.canonical_key()
            gate_factor = 1.0 if lot_weights is None else float(lot_weights.get(key, 1.0))
            if not math.isfinite(gate_factor) or gate_factor <= 0.0:
                continue
            if not math.isfinite(vec.lot_volume_l) or vec.lot_volume_l <= 0.0:
                continue

            eff_vol = Decimal(str(vec.lot_volume_l)) * Decimal(str(gate_factor))
            if eff_vol <= Decimal(0):
                continue

            d_feats = [Decimal(str(x)) for x in vec.scaled_features]
            pred = d_bias + sum((w * x for w, x in zip(d_weights, d_feats)), Decimal(0))
            residual = pred - Decimal(str(vec.fame_yield_pct))

            coeff = _TWO_DEC * eff_vol * residual
            for idx in range(FEATURE_DIM):
                grad_ticks[idx] += _quantize_tick(coeff * d_feats[idx])
            bias_tick += _quantize_tick(coeff)
            sq_err_tick += _quantize_tick(eff_vol * residual * residual)
            vol_tick += _quantize_tick(eff_vol)
            active_count += 1
            used_keys.append(key)

    return GradientAccumulator(
        profile_version=pinned_version,
        grad_ticks=tuple(grad_ticks),
        bias_grad_tick=bias_tick,
        sq_error_tick=sq_err_tick,
        volume_tick=vol_tick,
        active_lot_count=active_count,
        canonical_lot_keys=tuple(used_keys),
    )


def merge_accumulators(accumulators: Sequence[GradientAccumulator]) -> GradientAccumulator:
    """Associatively and commutatively combine partial micro-batch or kettle-shard accumulators."""
    if not accumulators:
        raise ReactorSumError("Cannot merge an empty sequence of GradientAccumulators")

    pinned_version = accumulators[0].profile_version
    grad_ticks = [0] * FEATURE_DIM
    bias_tick = 0
    sq_err_tick = 0
    vol_tick = 0
    active_count = 0
    all_keys: list[tuple[str, str, int]] = []

    for acc in accumulators:
        if acc.profile_version != pinned_version:
            raise ReactorSumError(
                f"Cannot merge accumulators across enzyme profiles: '{pinned_version}' vs '{acc.profile_version}'"
            )
        if len(acc.grad_ticks) != FEATURE_DIM:
            raise ReactorSumError(f"Accumulator gradient dimension mismatch: {len(acc.grad_ticks)}")
        for idx in range(FEATURE_DIM):
            grad_ticks[idx] += acc.grad_ticks[idx]
        bias_tick += acc.bias_grad_tick
        sq_err_tick += acc.sq_error_tick
        vol_tick += acc.volume_tick
        active_count += acc.active_lot_count
        all_keys.extend(acc.canonical_lot_keys)

    all_keys.sort()
    return GradientAccumulator(
        profile_version=pinned_version,
        grad_ticks=tuple(grad_ticks),
        bias_grad_tick=bias_tick,
        sq_error_tick=sq_err_tick,
        volume_tick=vol_tick,
        active_lot_count=active_count,
        canonical_lot_keys=tuple(all_keys),
    )


def reduce_kettle_shards(
    vectors: Sequence[ScaledFeedstockVector],
    weights: Sequence[float],
    bias: float,
    profile_version: str | None = None,
    lot_weights: Mapping[tuple[str, str, int], float] | None = None,
) -> tuple[GradientAccumulator, dict[str, GradientAccumulator]]:
    """Group vectors by kettle_id, reduce each kettle independently, and merge deterministically."""
    if not vectors:
        if not profile_version:
            raise ReactorSumError("profile_version is required for empty kettle shard reduction")
        return empty_accumulator(profile_version), {}

    grouped: dict[str, list[ScaledFeedstockVector]] = {}
    for vec in vectors:
        grouped.setdefault(vec.kettle_id, []).append(vec)

    per_kettle: dict[str, GradientAccumulator] = {}
    for kettle_id in sorted(grouped):
        per_kettle[kettle_id] = reduce_scaled_lots(
            grouped[kettle_id],
            weights=weights,
            bias=bias,
            profile_version=profile_version,
            lot_weights=lot_weights,
        )
    merged = merge_accumulators([per_kettle[k] for k in sorted(per_kettle)])
    return merged, per_kettle


def summarize_reduction(accumulator: GradientAccumulator, shard_count: int = 1) -> ShardReductionReport:
    """Build a human- and API-readable reduction summary from a GradientAccumulator."""
    return ShardReductionReport(
        profile_version=accumulator.profile_version,
        shard_count=shard_count,
        active_lot_count=accumulator.active_lot_count,
        total_volume_l=accumulator.total_volume_l(),
        mean_gradients=accumulator.mean_gradients(),
        mean_bias_gradient=accumulator.mean_bias_gradient(),
        weighted_rmse=accumulator.weighted_rmse(),
        grad_l2_norm=accumulator.grad_l2_norm(),
        digest=accumulator.deterministic_digest(),
    )
