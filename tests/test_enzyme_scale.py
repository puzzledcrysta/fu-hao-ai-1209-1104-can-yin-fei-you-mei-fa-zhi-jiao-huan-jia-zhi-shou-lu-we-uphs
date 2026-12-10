"""Unit tests for shift-invariant feedstock scaling, sentinels, and zero-variance guards."""

from __future__ import annotations

import math
import unittest

from biodiesel_yield_sync.enzyme_scale.contracts import EnzymeScaleError
from biodiesel_yield_sync.enzyme_scale.service import (
    Z_CLIP_BOUND,
    compute_feedstock_moments,
    derive_profile_from_calibration_lots,
    is_sensor_sentinel,
    scale_from_store,
    scale_with_profile,
)
from biodiesel_yield_sync.kettle_store.contracts import EnzymeProfile
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.contracts import FeedstockLot


def _make_lot(
    idx: int,
    water_ppm: float = 800.0,
    lipase_wt: float = 3.2,
    rpm: float = 380.0,
    ffa: float = 4.2,
    is_void: bool = False,
) -> FeedstockLot:
    return FeedstockLot(
        kettle_id=f"KTL-0{(idx % 3) + 1}",
        feed_lot=f"WCO-{idx:03d}",
        free_fatty_acid_pct=ffa,
        methanol_molar_ratio=4.5,
        lipase_dosage_wt=lipase_wt,
        water_content_ppm=water_ppm,
        reactor_temp_c=42.0,
        agitation_rpm=rpm,
        fame_yield_pct=86.5,
        lot_volume_l=300.0,
        is_void_slot=is_void,
        batch_ts=1735689600 + idx * 60,
    )


class TestEnzymeScale(unittest.TestCase):
    def test_large_offset_water_ppm_moments_stability(self) -> None:
        base_offset = 1_000_000_000.0
        deltas = [0.1, 0.3, 0.5, 0.7, 0.9]
        lots = [
            _make_lot(i, water_ppm=base_offset + d, rpm=10_000_000.0 + d * 10.0)
            for i, d in enumerate(deltas)
        ]
        moments = compute_feedstock_moments(lots)
        water_m = moments[3]
        rpm_m = moments[5]

        # Exact variance of [0.1, 0.3, 0.5, 0.7, 0.9] is 0.08
        self.assertAlmostEqual(water_m.variance, 0.08, places=10)
        self.assertAlmostEqual(water_m.std_dev, math.sqrt(0.08), places=10)
        self.assertAlmostEqual(rpm_m.variance, 8.0, places=9)
        self.assertFalse(water_m.zero_variance_guarded)

    def test_zero_variance_and_extreme_scale_guard(self) -> None:
        lots = [_make_lot(i, lipase_wt=3.5, water_ppm=800.0 + i * 20.0) for i in range(6)]
        moments = compute_feedstock_moments(lots)
        lipase_m = moments[2]
        self.assertTrue(lipase_m.zero_variance_guarded)
        self.assertEqual(lipase_m.variance, 0.0)
        self.assertEqual(lipase_m.std_dev, 1.0)

        profile = EnzymeProfile(
            profile_version="ENZ-ZERO",
            enzyme_lot_code="LOT-Z",
            feature_centers=(4.2, 4.5, 3.5, 800.0, 42.0, 380.0),
            feature_scales=(0.0, 1.0, 1e-18, 1e-12, 1.0, 1.0),
            activity_decay=0.01,
            is_active=True,
            created_at=1,
        )
        extreme_lot = _make_lot(99, water_ppm=1e12, lipase_wt=3.5)
        vecs, diag = scale_with_profile([extreme_lot], profile)
        self.assertEqual(len(vecs), 1)
        self.assertTrue(all(math.isfinite(x) for x in vecs[0].scaled_features))
        self.assertEqual(vecs[0].scaled_features[3], Z_CLIP_BOUND)
        self.assertGreaterEqual(diag.clamped_features, 1)

    def test_sentinel_and_void_slot_filtering(self) -> None:
        store = KettleStore(":memory:")
        try:
            lots = [
                _make_lot(1, water_ppm=820.0),
                _make_lot(2, water_ppm=-999.0),
                _make_lot(3, water_ppm=float("nan")),
                _make_lot(4, water_ppm=99999.0),
                _make_lot(5, water_ppm=810.0, is_void=True),
                _make_lot(6, ffa=55.0),
            ]
            profile, vecs, diag = scale_from_store(lots, store)
            self.assertEqual(profile.profile_version, "ENZ-V1")
            self.assertEqual(len(vecs), 1)
            self.assertEqual(vecs[0].feed_lot, "WCO-001")
            self.assertEqual(diag.void_skipped, 1)
            self.assertEqual(diag.sentinel_filtered, 3)
            self.assertEqual(diag.range_filtered, 1)
        finally:
            store.close()

    def test_water_baseline_offset_equivalence(self) -> None:
        store = KettleStore(":memory:")
        try:
            profile = store.get_active_profile()
            plain = [_make_lot(i, water_ppm=700.0 + i * 25.0) for i in range(4)]
            shifted = [_make_lot(i, water_ppm=5_000_000.0 + 700.0 + i * 25.0) for i in range(4)]
            v_plain, _ = scale_with_profile(plain, profile, water_baseline_offset=0.0)
            v_shifted, _ = scale_with_profile(shifted, profile, water_baseline_offset=5_000_000.0)
            for vp, vs in zip(v_plain, v_shifted):
                for a, b in zip(vp.scaled_features, vs.scaled_features):
                    self.assertAlmostEqual(a, b, places=12)
        finally:
            store.close()

    def test_derive_profile_from_calibration_lots(self) -> None:
        lots = [_make_lot(i, ffa=3.0 + i * 0.5, lipase_wt=3.0) for i in range(5)]
        derived = derive_profile_from_calibration_lots(lots, "ENZ-CAL", "LIPASE-CAL", created_at=100)
        self.assertEqual(derived.profile_version, "ENZ-CAL")
        self.assertEqual(len(derived.feature_centers), 6)
        self.assertEqual(derived.feature_scales[2], 1.0)

    def test_empty_valid_lots_raises_and_sentinel_detector(self) -> None:
        self.assertTrue(is_sensor_sentinel(-999.0))
        self.assertTrue(is_sensor_sentinel(float("inf")))
        self.assertFalse(is_sensor_sentinel(42.0))
        with self.assertRaises(EnzymeScaleError):
            compute_feedstock_moments([_make_lot(1, is_void=True)])


if __name__ == "__main__":
    unittest.main()
