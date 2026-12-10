"""Unit tests for pre/post FAME yield reconciliation and watermark consistency audits."""

from __future__ import annotations

import unittest

from biodiesel_yield_sync.acid_gate.service import arbitrate_acid_gate
from biodiesel_yield_sync.enzyme_scale.service import scale_with_profile
from biodiesel_yield_sync.ester_step.service import apply_accumulated_step
from biodiesel_yield_sync.kettle_store.contracts import FameCheckpoint
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.service import build_synthetic_feedstock
from biodiesel_yield_sync.reactor_sum.service import reduce_scaled_lots
from biodiesel_yield_sync.yield_check.contracts import ReconcilePolicy, YieldCheckError
from biodiesel_yield_sync.yield_check.service import (
    audit_store_watermark,
    evaluate_yield_metrics,
    reconcile_batch_update,
)


class TestYieldCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KettleStore(":memory:")
        self.profile = self.store.get_active_profile()

    def tearDown(self) -> None:
        self.store.close()

    def test_reconcile_batch_update_improves_or_aligns_rmse(self) -> None:
        pre_ckpt = self.store.get_active_checkpoint()
        lots = build_synthetic_feedstock(count=36, seed=61, void_ratio=0.05, high_ffa_ratio=0.03)
        vecs, _ = scale_with_profile(lots, self.profile)
        gate = arbitrate_acid_gate(vecs, pre_ckpt.weights, pre_ckpt.bias)
        acc = reduce_scaled_lots(vecs, pre_ckpt.weights, pre_ckpt.bias, lot_weights=gate.lot_weight_map)
        step = apply_accumulated_step(
            self.store, acc, "REC-B1", "idem-rec-b1", expected_revision=pre_ckpt.revision, gate_result=gate
        )
        rec = reconcile_batch_update("REC-B1", vecs, pre_ckpt, step.checkpoint, gate_result=gate)

        self.assertEqual(rec.pre_revision, 0)
        self.assertEqual(rec.post_revision, 1)
        self.assertGreater(rec.evaluated_lots, 20)
        self.assertLessEqual(rec.post_rmse, rec.pre_rmse + 0.05)
        self.assertFalse(rec.hold_recommended)
        self.assertEqual(len(rec.reconcile_digest), 24)

    def test_reconcile_recommends_hold_on_rmse_regression(self) -> None:
        pre_ckpt = self.store.get_active_checkpoint()
        lots = build_synthetic_feedstock(count=20, seed=62, void_ratio=0.0, high_ffa_ratio=0.0)
        vecs, _ = scale_with_profile(lots, self.profile)
        bad_post = FameCheckpoint(
            revision=1,
            profile_version=pre_ckpt.profile_version,
            weights=(8.0, -7.0, -6.0, 5.0, 4.0, -4.0),
            bias=50.0,
            total_lots=20,
            total_volume_l=5000.0,
            step_count=1,
            digest="bad-digest",
            is_active=True,
            created_at=100,
        )
        rec = reconcile_batch_update(
            "REC-BAD", vecs, pre_ckpt, bad_post, policy=ReconcilePolicy(max_rmse_regression_pct=0.5)
        )
        self.assertTrue(rec.hold_recommended)
        self.assertIn("rmse_regression_exceeded", rec.hold_reason)

    def test_watermark_audit_remains_consistent_after_rollback(self) -> None:
        lots1 = build_synthetic_feedstock(count=18, seed=63, void_ratio=0.0, high_ffa_ratio=0.0)
        lots2 = build_synthetic_feedstock(count=15, seed=64, void_ratio=0.0, high_ffa_ratio=0.0)

        ckpt0 = self.store.get_active_checkpoint()
        vecs1, _ = scale_with_profile(lots1, self.profile)
        acc1 = reduce_scaled_lots(vecs1, ckpt0.weights, ckpt0.bias)
        step1 = apply_accumulated_step(self.store, acc1, "WM-1", "idem-wm-1", expected_revision=0)

        vecs2, _ = scale_with_profile(lots2, self.profile)
        acc2 = reduce_scaled_lots(vecs2, step1.checkpoint.weights, step1.checkpoint.bias)
        apply_accumulated_step(self.store, acc2, "WM-2", "idem-wm-2", expected_revision=1)

        self.store.rollback_to_revision(1, reason="reconcile_hold")
        audit = audit_store_watermark(self.store)
        self.assertTrue(audit.watermark_consistent)
        self.assertEqual(audit.active_revision, 1)
        self.assertEqual(audit.checkpoint_total_lots, len(vecs1))
        self.assertEqual(audit.ledger_committed_lots, len(vecs1))
        self.assertEqual(audit.rolled_back_commits, 1)

    def test_evaluate_yield_metrics_respects_zero_weight_isolation(self) -> None:
        ckpt = self.store.get_active_checkpoint()
        lots = build_synthetic_feedstock(count=12, seed=65, void_ratio=0.0, high_ffa_ratio=0.0)
        vecs, _ = scale_with_profile(lots, self.profile)
        zero_map = {v.canonical_key(): 0.0 for v in vecs}
        mae, rmse, max_err, count = evaluate_yield_metrics(vecs, ckpt.weights, ckpt.bias, lot_weights=zero_map)
        self.assertEqual((mae, rmse, max_err, count), (0.0, 0.0, 0.0, 0))

    def test_cross_profile_reconciliation_raises(self) -> None:
        pre_ckpt = self.store.get_active_checkpoint()
        _, v2_ckpt = self.store.register_profile(
            "ENZ-V2", "LOT-2", (4.0, 4.5, 3.2, 800.0, 42.0, 380.0), (2.5, 1.2, 1.1, 450.0, 4.0, 90.0), activate=True
        )
        assert v2_ckpt is not None
        with self.assertRaises(YieldCheckError):
            reconcile_batch_update("CROSS-PROF", [], pre_ckpt, v2_ckpt)

    def test_invalid_reconcile_policy_raises(self) -> None:
        with self.assertRaises(YieldCheckError):
            ReconcilePolicy(max_isolated_ratio=1.5).validate()


if __name__ == "__main__":
    unittest.main()
