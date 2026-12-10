"""Unit tests for gradient clipping, lipase decay scheduling, and version-pinned steps."""

from __future__ import annotations

import unittest

from biodiesel_yield_sync.acid_gate.service import arbitrate_acid_gate
from biodiesel_yield_sync.enzyme_scale.service import scale_with_profile
from biodiesel_yield_sync.ester_step.contracts import EsterStepError, StepConfig
from biodiesel_yield_sync.ester_step.service import (
    apply_accumulated_step,
    clip_gradient_vector,
    compute_decayed_lr,
    compute_next_parameters,
)
from biodiesel_yield_sync.kettle_store.contracts import (
    OptimisticLockConflictError,
    ProfileVersionMismatchError,
)
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.service import build_synthetic_feedstock
from biodiesel_yield_sync.reactor_sum.service import empty_accumulator, reduce_scaled_lots


class TestEsterStep(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KettleStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_stale_profile_version_rejected_after_switch_and_rollback(self) -> None:
        v1_profile = self.store.get_active_profile()
        ckpt0 = self.store.get_active_checkpoint()
        lots = build_synthetic_feedstock(count=24, seed=19, void_ratio=0.05)
        vecs_v1, _ = scale_with_profile(lots, v1_profile)
        acc_v1 = reduce_scaled_lots(vecs_v1, ckpt0.weights, ckpt0.bias)

        # Switch to ENZ-V2; stale ENZ-V1 accumulator must be rejected.
        v2_profile, v2_ckpt = self.store.register_profile(
            profile_version="ENZ-V2",
            enzyme_lot_code="LIPASE-435-V2",
            feature_centers=(4.0, 4.5, 3.3, 760.0, 42.0, 385.0),
            feature_scales=(2.4, 1.1, 1.0, 420.0, 4.0, 88.0),
            activate=True,
        )
        assert v2_ckpt is not None
        with self.assertRaises(ProfileVersionMismatchError):
            apply_accumulated_step(
                self.store, acc_v1, batch_id="B-STALE", idempotency_key="k-stale-v1", expected_revision=v2_ckpt.revision
            )

        # Build valid V2 accumulator, then roll back to rev 0 (ENZ-V1); V2 accumulator must now be rejected.
        vecs_v2, _ = scale_with_profile(lots, v2_profile)
        acc_v2 = reduce_scaled_lots(vecs_v2, v2_ckpt.weights, v2_ckpt.bias)
        self.store.rollback_to_revision(0, reason="revert_to_v1")
        with self.assertRaises(ProfileVersionMismatchError):
            apply_accumulated_step(
                self.store, acc_v2, batch_id="B-STALE-V2", idempotency_key="k-stale-v2", expected_revision=0
            )

    def test_lipase_activity_decay_lr_schedule(self) -> None:
        lr0 = compute_decayed_lr(0.05, activity_decay=0.05, step_count=0, min_lr=0.005)
        lr10 = compute_decayed_lr(0.05, activity_decay=0.05, step_count=10, min_lr=0.005)
        lr_floor = compute_decayed_lr(0.05, activity_decay=0.05, step_count=5000, min_lr=0.005)
        self.assertAlmostEqual(lr0, 0.05)
        self.assertLess(lr10, lr0)
        self.assertAlmostEqual(lr_floor, 0.005)

    def test_l2_gradient_clipping_bounds_norm(self) -> None:
        grads, bias_g, raw_n, clip_n, clipped = clip_gradient_vector(
            [10.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0, max_norm=4.0
        )
        self.assertTrue(clipped)
        self.assertAlmostEqual(raw_n, 10.0, places=9)
        self.assertAlmostEqual(clip_n, 4.0, places=9)
        self.assertAlmostEqual(grads[0], 4.0, places=9)
        self.assertAlmostEqual(bias_g, 0.0)

    def test_apply_step_and_idempotent_replay_behavior(self) -> None:
        profile = self.store.get_active_profile()
        ckpt0 = self.store.get_active_checkpoint()
        lots = build_synthetic_feedstock(count=30, seed=29, void_ratio=0.1, high_ffa_ratio=0.1)
        vecs, _ = scale_with_profile(lots, profile)
        gate = arbitrate_acid_gate(vecs, ckpt0.weights, ckpt0.bias)
        acc = reduce_scaled_lots(vecs, ckpt0.weights, ckpt0.bias, lot_weights=gate.lot_weight_map)

        out1 = apply_accumulated_step(
            self.store, acc, batch_id="B-001", idempotency_key="idem-001", expected_revision=0, gate_result=gate
        )
        out2 = apply_accumulated_step(
            self.store, acc, batch_id="B-001", idempotency_key="idem-001", expected_revision=0, gate_result=gate
        )
        self.assertFalse(out1.idempotent_replay)
        self.assertTrue(out2.idempotent_replay)
        self.assertEqual(out1.revision, 1)
        self.assertEqual(out2.revision, 1)
        self.assertEqual(out1.checkpoint.weights, out2.checkpoint.weights)

    def test_optimistic_lock_conflict_on_stale_expected_revision(self) -> None:
        profile = self.store.get_active_profile()
        ckpt0 = self.store.get_active_checkpoint()
        lots = build_synthetic_feedstock(count=18, seed=31, void_ratio=0.0)
        vecs, _ = scale_with_profile(lots, profile)
        acc = reduce_scaled_lots(vecs, ckpt0.weights, ckpt0.bias)
        apply_accumulated_step(self.store, acc, "B-1", "idem-1", expected_revision=0)

        with self.assertRaises(OptimisticLockConflictError):
            apply_accumulated_step(self.store, acc, "B-2", "idem-2", expected_revision=0)

    def test_zero_active_volume_step_rejected(self) -> None:
        profile = self.store.get_active_profile()
        ckpt0 = self.store.get_active_checkpoint()
        empty_acc = empty_accumulator(profile.profile_version)
        with self.assertRaises(EsterStepError):
            compute_next_parameters(ckpt0, empty_acc, profile, StepConfig())


if __name__ == "__main__":
    unittest.main()
