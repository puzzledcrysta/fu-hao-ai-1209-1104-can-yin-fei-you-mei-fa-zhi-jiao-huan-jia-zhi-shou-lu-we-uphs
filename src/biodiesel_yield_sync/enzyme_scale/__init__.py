"""Public facade for feedstock feature scaling, sentinel filtering, and moment guards."""

from biodiesel_yield_sync.enzyme_scale.contracts import (
    EnzymeScaleError,
    FeatureMoments,
    ScaledFeedstockVector,
    ScalingDiagnostics,
)
from biodiesel_yield_sync.enzyme_scale.service import (
    SCALE_FLOOR,
    SENSOR_SENTINELS,
    Z_CLIP_BOUND,
    compute_feedstock_moments,
    derive_profile_from_calibration_lots,
    is_physically_valid_lot,
    is_sensor_sentinel,
    scale_from_store,
    scale_with_profile,
)

__all__ = [
    "EnzymeScaleError",
    "FeatureMoments",
    "SCALE_FLOOR",
    "SENSOR_SENTINELS",
    "ScaledFeedstockVector",
    "ScalingDiagnostics",
    "Z_CLIP_BOUND",
    "compute_feedstock_moments",
    "derive_profile_from_calibration_lots",
    "is_physically_valid_lot",
    "is_sensor_sentinel",
    "scale_from_store",
    "scale_with_profile",
]
