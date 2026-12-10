"""Unit tests for high-FFA tail down-weighting and outlier kettle quarantine arbitration."""

from __future__ import annotations

import unittest

from biodiesel_yield_sync.acid_gate.contracts import AcidGateError, AcidGatePolicy
from biodiesel_yield_sync.acid_gate.service import (
    arbitrate_acid_gate,
    compute_tail_attenuation,
    summarize_gate_result,
)
from biodiesel_yield_sync.enzyme_scale.service import scale_with_profile
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.contracts import FeedstockLot


def _lot(
    kettle_id: str,
    feed_lot: str,
    ffa: float,
    water_ppm: float = 800.0,
    yield_pct: float = 86.0,
    ts: int = 1000,
) -> FeedstockLot:
    return FeedstockLot(
        kettle_id=kettle_id,
        feed_lot=feed_lot,
        free_fatty_acid_pct=ffa,
        methanol_molar_ratio=4.5,
        lipase_dosage_wt=3.2,
        water_content_ppm=water_ppm,
        reactor_temp_c=42.0,
        agitation_rpm=380.0,
        fame_yield_pct=yield_pct,
        lot_volume_l=300.0,
        is_void_slot=False,
        batch_ts=ts,
    )


class TestAcidGate(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KettleStore(":memory:")
        self.profile = self.store.get_active_profile()
        self.ckpt = self.store.get_active_checkpoint()

    def tearDown(self) -> None:
        self.store.close()

    def test_high_ffa_tail_preserved_with_smooth_downweight(self) -> None:
        policy = AcidGatePolicy()
        action, weight, reason = compute_tail_attenuation(
            ffa_pct=11.25, water_ppm=900.0, abs_residual=1.5, policy=policy
        )
        self.assertEqual(action, "downweight")
        self.assertGreater(weight, policy.min_tail_weight)
        self.assertLess(weight, 1.0)
        self.assertIn("tail_high_ffa", reason)

    def test_extreme_ffa_and_water_lots_are_hard_isolated(self) -> None:
        lots = [
            _lot("KTL-01", "OK-1", ffa=3.5, water_ppm=750.0, ts=1),
            _lot("KTL-01", "TAIL-1", ffa=10.5, water_ppm=900.0, ts=2),
            _lot("KTL-02", "SOAP-1", ffa=16.2, water_ppm=850.0, ts=3),
            _lot("KTL-02", "HYDRO-1", ffa=4.0, water_ppm=5200.0, ts=4),
        ]
        vecs, _ = scale_with_profile(lots, self.profile)
        result = arbitrate_acid_gate(vecs, self.ckpt.weights, self.ckpt.bias)

        self.assertEqual(result.accepted_count, 1)
        self.assertEqual(result.downweighted_count, 1)
        self.assertEqual(result.isolated_count, 2)
        self.assertEqual(len(result.isolated_records), 2)
        self.assertTrue(result.requires_batch_hold)

    def test_kettle_quorum_quarantines_entire_poisoned_kettle(self) -> None:
        lots = [
            _lot("KTL-BAD", "BAD-1", ffa=17.0, ts=1),
            _lot("KTL-BAD", "BAD-2", ffa=16.0, ts=2),
            _lot("KTL-BAD", "GOOD-IN-BAD-KETTLE", ffa=3.8, ts=3),
            _lot("KTL-OK", "OK-1", ffa=3.5, ts=4),
            _lot("KTL-OK", "OK-2", ffa=4.1, ts=5),
            _lot("KTL-OK", "OK-3", ffa=4.4, ts=6),
        ]
        vecs, _ = scale_with_profile(lots, self.profile)
        result = arbitrate_acid_gate(vecs, self.ckpt.weights, self.ckpt.bias)

        kettle_map = {ks.kettle_id: ks for ks in result.kettle_summaries}
        self.assertTrue(kettle_map["KTL-BAD"].kettle_quarantined)
        self.assertEqual(kettle_map["KTL-BAD"].isolated_count, 3)
        self.assertFalse(kettle_map["KTL-OK"].kettle_quarantined)
        self.assertEqual(kettle_map["KTL-OK"].accepted_count, 3)

    def test_extreme_yield_residual_outlier_isolated(self) -> None:
        lots = [
            _lot("KTL-01", "NORMAL-1", ffa=4.0, yield_pct=86.2, ts=1),
            _lot("KTL-01", "RESIDUAL-SPIKE", ffa=4.0, yield_pct=45.0, ts=2),
        ]
        vecs, _ = scale_with_profile(lots, self.profile)
        result = arbitrate_acid_gate(vecs, self.ckpt.weights, self.ckpt.bias)
        by_lot = {d.feed_lot: d for d in result.decisions}
        self.assertEqual(by_lot["RESIDUAL-SPIKE"].action, "isolate")
        self.assertEqual(by_lot["RESIDUAL-SPIKE"].reason_code, "extreme_yield_residual_outlier")

    def test_empty_vector_gate_recommends_hold_and_summary_serializes(self) -> None:
        result = arbitrate_acid_gate([], self.ckpt.weights, self.ckpt.bias)
        self.assertTrue(result.requires_batch_hold)
        summary = summarize_gate_result(result)
        self.assertEqual(summary["isolated_count"], 0)
        self.assertTrue(summary["requires_batch_hold"])

    def test_invalid_policy_thresholds_raise(self) -> None:
        bad_policy = AcidGatePolicy(soft_ffa_pct=16.0, hard_ffa_pct=12.0)
        with self.assertRaises(AcidGateError):
            bad_policy.validate()


if __name__ == "__main__":
    unittest.main()
