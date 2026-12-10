"""Shift-invariant feedstock scaling, sentinel filtering, and zero-variance protection."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from biodiesel_yield_sync.enzyme_scale.contracts import (
    EnzymeScaleError,
    FeatureMoments,
    ScaledFeedstockVector,
    ScalingDiagnostics,
)
from biodiesel_yield_sync.kettle_store.contracts import EnzymeProfile
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.contracts import FEATURE_NAMES, FeedstockLot

SENSOR_SENTINELS: tuple[float, ...] = (-999.0, -9999.0, 99999.0)
SCALE_FLOOR: float = 1e-6
ZERO_VARIANCE_EPS: float = 1e-12
Z_CLIP_BOUND: float = 12.0


def is_sensor_sentinel(value: float) -> bool:
    """Detect non-finite values and instrumentation disconnect sentinel codes."""
    if not math.isfinite(value):
        return True
    return any(math.isclose(value, sentinel, rel_tol=0.0, abs_tol=1e-9) for sentinel in SENSOR_SENTINELS)


def is_physically_valid_lot(lot: FeedstockLot) -> tuple[bool, str]:
    """Validate that a non-void lot contains finite, non-sentinel, physically reachable values."""
    if lot.is_void_slot:
        return False, "void"
    all_values = lot.feature_tuple() + (lot.fame_yield_pct, lot.lot_volume_l)
    if any(is_sensor_sentinel(val) for val in all_values):
        return False, "sentinel"
    if lot.free_fatty_acid_pct < 0.0 or lot.free_fatty_acid_pct > 35.0:
        return False, "range"
    if lot.methanol_molar_ratio <= 0.0 or lot.methanol_molar_ratio > 25.0:
        return False, "range"
    if lot.lipase_dosage_wt <= 0.0 or lot.lipase_dosage_wt > 30.0:
        return False, "range"
    if lot.water_content_ppm < 0.0:
        return False, "range"
    if lot.reactor_temp_c < 5.0 or lot.reactor_temp_c > 95.0:
        return False, "range"
    if lot.agitation_rpm < 0.0:
        return False, "range"
    if lot.fame_yield_pct < 0.0 or lot.fame_yield_pct > 100.0:
        return False, "range"
    if lot.lot_volume_l <= 0.0:
        return False, "range"
    return True, "ok"


def compute_feedstock_moments(lots: Sequence[FeedstockLot]) -> tuple[FeatureMoments, ...]:
    """Compute shift-invariant, order-independent mean and variance across valid lots."""
    valid_lots = sorted(
        (lot for lot in lots if is_physically_valid_lot(lot)[0]),
        key=lambda item: item.canonical_key(),
    )
    if not valid_lots:
        raise EnzymeScaleError("Cannot compute feedstock moments from zero valid lots")

    count = len(valid_lots)
    moments: list[FeatureMoments] = []

    with localcontext() as ctx:
        ctx.prec = 34
        d_count = Decimal(count)
        for feat_idx, feat_name in enumerate(FEATURE_NAMES):
            values = [Decimal(str(lot.feature_tuple()[feat_idx])) for lot in valid_lots]
            anchor = values[0]
            shifted = [val - anchor for val in values]
            shifted_mean = sum(shifted, Decimal(0)) / d_count
            mean_val = anchor + shifted_mean

            sq_dev_sum = sum(((s - shifted_mean) * (s - shifted_mean) for s in shifted), Decimal(0))
            variance_dec = sq_dev_sum / d_count
            if variance_dec < Decimal(0):
                variance_dec = Decimal(0)
            variance_f = float(variance_dec)
            guarded = variance_f < ZERO_VARIANCE_EPS
            std_dev = 1.0 if guarded else math.sqrt(variance_f)

            moments.append(
                FeatureMoments(
                    feature_name=feat_name,
                    count=count,
                    mean=float(mean_val),
                    variance=0.0 if guarded else variance_f,
                    std_dev=std_dev,
                    anchor_offset=float(anchor),
                    zero_variance_guarded=guarded,
                )
            )
    return tuple(moments)


def scale_with_profile(
    lots: Sequence[FeedstockLot],
    profile: EnzymeProfile,
    water_baseline_offset: float = 0.0,
) -> tuple[tuple[ScaledFeedstockVector, ...], ScalingDiagnostics]:
    """Scale valid feedstock lots using a pinned EnzymeProfile with overflow and zero-scale guards."""
    if len(profile.feature_centers) != len(FEATURE_NAMES) or len(profile.feature_scales) != len(FEATURE_NAMES):
        raise EnzymeScaleError(
            f"EnzymeProfile {profile.profile_version} must define {len(FEATURE_NAMES)} centers and scales"
        )

    vectors: list[ScaledFeedstockVector] = []
    void_skipped = 0
    sentinel_filtered = 0
    range_filtered = 0
    clamped_features = 0

    with localcontext() as ctx:
        ctx.prec = 34
        centers = [Decimal(str(c)) for c in profile.feature_centers]
        scales = [Decimal(str(max(abs(s), SCALE_FLOOR))) for s in profile.feature_scales]
        water_offset_dec = Decimal(str(water_baseline_offset))

        for lot in lots:
            valid, reason = is_physically_valid_lot(lot)
            if not valid:
                if reason == "void":
                    void_skipped += 1
                elif reason == "sentinel":
                    sentinel_filtered += 1
                else:
                    range_filtered += 1
                continue

            raw_feats = lot.feature_tuple()
            scaled_vals: list[float] = []
            for idx, raw_val in enumerate(raw_feats):
                val_dec = Decimal(str(raw_val))
                if idx == 3 and water_baseline_offset != 0.0:
                    val_dec -= water_offset_dec
                z_dec = (val_dec - centers[idx]) / scales[idx]
                z_float = float(z_dec)
                if not math.isfinite(z_float):
                    z_float = Z_CLIP_BOUND if z_dec > 0 else -Z_CLIP_BOUND
                    clamped_features += 1
                elif z_float > Z_CLIP_BOUND:
                    z_float = Z_CLIP_BOUND
                    clamped_features += 1
                elif z_float < -Z_CLIP_BOUND:
                    z_float = -Z_CLIP_BOUND
                    clamped_features += 1
                scaled_vals.append(z_float)

            effective_water = lot.water_content_ppm - water_baseline_offset
            vectors.append(
                ScaledFeedstockVector(
                    kettle_id=lot.kettle_id,
                    feed_lot=lot.feed_lot,
                    batch_ts=lot.batch_ts,
                    profile_version=profile.profile_version,
                    scaled_features=tuple(scaled_vals),
                    fame_yield_pct=lot.fame_yield_pct,
                    lot_volume_l=lot.lot_volume_l,
                    raw_ffa_pct=lot.free_fatty_acid_pct,
                    raw_water_ppm=effective_water,
                )
            )

    diagnostics = ScalingDiagnostics(
        profile_version=profile.profile_version,
        total_input=len(lots),
        scaled_count=len(vectors),
        void_skipped=void_skipped,
        sentinel_filtered=sentinel_filtered,
        range_filtered=range_filtered,
        clamped_features=clamped_features,
    )
    return tuple(vectors), diagnostics


def scale_from_store(
    lots: Sequence[FeedstockLot],
    store: KettleStore,
    water_baseline_offset: float = 0.0,
) -> tuple[EnzymeProfile, tuple[ScaledFeedstockVector, ...], ScalingDiagnostics]:
    """Load the active enzyme profile from KettleStore and normalize incoming feedstock lots."""
    profile = store.get_active_profile()
    vectors, diagnostics = scale_with_profile(lots, profile, water_baseline_offset=water_baseline_offset)
    return profile, vectors, diagnostics


def derive_profile_from_calibration_lots(
    lots: Sequence[FeedstockLot],
    profile_version: str,
    enzyme_lot_code: str,
    activity_decay: float = 0.015,
    created_at: int = 0,
) -> EnzymeProfile:
    """Calibrate a new EnzymeProfile from shift-invariant feedstock moments with zero-scale protection."""
    moments = compute_feedstock_moments(lots)
    centers = tuple(m.mean for m in moments)
    scales = tuple(max(m.std_dev, SCALE_FLOOR) for m in moments)
    return EnzymeProfile(
        profile_version=profile_version,
        enzyme_lot_code=enzyme_lot_code,
        feature_centers=centers,
        feature_scales=scales,
        activity_decay=activity_decay,
        is_active=False,
        created_at=created_at,
    )
