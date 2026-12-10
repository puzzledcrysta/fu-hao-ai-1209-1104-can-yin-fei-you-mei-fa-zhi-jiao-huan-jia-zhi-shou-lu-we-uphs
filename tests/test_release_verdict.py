"""Unit tests for deterministic release verdicts and snapshot-based reconciliation reads."""

from __future__ import annotations

import random
import threading
import unittest

from biodiesel_yield_sync.acid_gate.service import arbitrate_acid_gate
from biodiesel_yield_sync.enzyme_scale.service import scale_with_profile
from biodiesel_yield_sync.ester_step.service import apply_accumulated_step, compute_next_parameters
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.service import build_synthetic_feedstock, shard_by_kettle, slice_micro_batches
from biodiesel_yield_sync.reactor_sum.service import reduce_scaled_lots
from biodiesel_yield_sync.yield_check.service import (
    audit_snapshot_watermark,
    issue_release_verdict,
    reconcile_batch_update,
)


def _verdict(store: KettleStore, vecs, label: str):
    profile = store.get_active_profile()
    ckpt = store.get_active_checkpoint()
    gate = arbitrate_acid_gate(vecs, ckpt.weights, ckpt.bias)
    acc = reduce_scaled_lots(
        vecs, ckpt.weights, ckpt.bias,
        profile_version=profile.profile_version, lot_weights=gate.lot_weight_map,
    )
    weights, bias, *_ = compute_next_parameters(ckpt, acc, profile)
    post = ckpt.__class__(
        revision=ckpt.revision + 1,
        profile_version=profile.profile_version,
        weights=weights,
        bias=bias,
        total_lots=ckpt.total_lots + acc.active_lot_count,
        total_volume_l=ckpt.total_volume_l + acc.total_volume_l(),
        step_count=ckpt.step_count + 1,
        digest=ckpt.digest,
        is_active=False,
        created_at=ckpt.created_at,
    )
    rec = reconcile_batch_update(label, vecs, ckpt, post, gate_result=gate)
    return issue_release_verdict(label, acc, post, gate, rec), weights, bias


class TestReleaseVerdictAndSnapshot(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KettleStore(":memory:")
        self.profile = self.store.get_active_profile()

    def tearDown(self) -> None:
        self.store.close()

    def test_release_verdict_invariant_under_shuffle_cut_and_shard(self) -> None:
        lots = build_synthetic_feedstock(count=28, seed=811, void_ratio=0.05, high_ffa_ratio=0.1)
        full_vecs, _ = scale_with_profile(lots, self.profile)
        full_verdict, full_w, full_b = _verdict(self.store, full_vecs, "BATCH-A")

        shuffled = list(full_vecs)
        random.Random(99).shuffle(shuffled)
        shuf_verdict, shuf_w, shuf_b = _verdict(self.store, shuffled, "BATCH-A-DIFFERENT-LABEL")

        cut_vecs = []
        for sl in slice_micro_batches(lots, micro_size=6):
            vecs, _ = scale_with_profile(sl.lots, self.profile)
            cut_vecs.extend(vecs)
        cut_verdict, cut_w, cut_b = _verdict(self.store, cut_vecs, "BATCH-A-CUT")

        shard_vecs = []
        for shard in shard_by_kettle(lots):
            vecs, _ = scale_with_profile(shard.lots, self.profile)
            shard_vecs.extend(vecs)
        shard_verdict, shard_w, shard_b = _verdict(self.store, shard_vecs, "BATCH-A-SHARD")

        digests = {
            full_verdict.verdict_digest,
            shuf_verdict.verdict_digest,
            cut_verdict.verdict_digest,
            shard_verdict.verdict_digest,
        }
        self.assertEqual(len(digests), 1)
        self.assertEqual(full_verdict.decision, shuf_verdict.decision)
        self.assertEqual(full_verdict.reason_codes, cut_verdict.reason_codes)
        for other_w in (shuf_w, cut_w, shard_w):
            self.assertTrue(all(abs(a - b) <= 1e-12 for a, b in zip(full_w, other_w)))
        for other_b in (shuf_b, cut_b, shard_b):
            self.assertLessEqual(abs(full_b - other_b), 1e-12)

    def test_hold_verdict_collects_gate_and_reconcile_reasons(self) -> None:
        lots = build_synthetic_feedstock(count=20, seed=812, void_ratio=0.0, high_ffa_ratio=0.0)
        vecs, _ = scale_with_profile(lots, self.profile)
        ckpt = self.store.get_active_checkpoint()
        from biodiesel_yield_sync.kettle_store.contracts import FameCheckpoint

        bad_post = FameCheckpoint(
            revision=1, profile_version=ckpt.profile_version,
            weights=(8.0, -7.0, -6.0, 5.0, 4.0, -4.0), bias=50.0,
            total_lots=20, total_volume_l=5000.0, step_count=1,
            digest="bad", is_active=True, created_at=1,
        )
        gate = arbitrate_acid_gate(vecs, ckpt.weights, ckpt.bias)
        acc = reduce_scaled_lots(
            vecs, ckpt.weights, ckpt.bias,
            profile_version=self.profile.profile_version, lot_weights=gate.lot_weight_map,
        )
        rec = reconcile_batch_update("HOLD-B", vecs, ckpt, bad_post, gate_result=gate)
        verdict = issue_release_verdict("HOLD-B", acc, bad_post, gate, rec)
        self.assertEqual(verdict.decision, "held")
        self.assertTrue(any("rmse_regression" in r for r in verdict.reason_codes))

    def test_snapshot_excludes_rolled_back_commits_after_rollback(self) -> None:
        lots1 = build_synthetic_feedstock(count=16, seed=813, void_ratio=0.0)
        lots2 = build_synthetic_feedstock(count=14, seed=814, void_ratio=0.0)
        ckpt = self.store.get_active_checkpoint()
        vecs1, _ = scale_with_profile(lots1, self.profile)
        acc1 = reduce_scaled_lots(
            vecs1, ckpt.weights, ckpt.bias, profile_version=self.profile.profile_version
        )
        step1 = apply_accumulated_step(self.store, acc1, "SNAP-1", "idem-snap-1", 0)
        vecs2, _ = scale_with_profile(lots2, self.profile)
        acc2 = reduce_scaled_lots(
            vecs2, step1.checkpoint.weights, step1.checkpoint.bias,
            profile_version=self.profile.profile_version,
        )
        apply_accumulated_step(self.store, acc2, "SNAP-2", "idem-snap-2", 1)

        snapshot_before = self.store.reconcile_snapshot()
        self.assertEqual(snapshot_before.active_revision, 2)
        self.assertEqual({c.new_revision for c in snapshot_before.effective_commits}, {1, 2})
        self.assertEqual(snapshot_before.rolled_back_commits, ())

        self.store.rollback_to_revision(1, reason="snap_test")
        snapshot_after = self.store.reconcile_snapshot()
        self.assertEqual(snapshot_after.active_revision, 1)
        self.assertEqual({c.new_revision for c in snapshot_after.effective_commits}, {1})
        self.assertEqual(len(snapshot_after.rolled_back_commits), 1)
        self.assertEqual(snapshot_after.rolled_back_commits[0].idempotency_key, "idem-snap-2")
        audit = audit_snapshot_watermark(snapshot_after)
        self.assertTrue(audit.watermark_consistent)

    def test_batch_hold_superseded_on_profile_switch_and_rollback(self) -> None:
        lots = build_synthetic_feedstock(count=16, seed=815, void_ratio=0.0)
        vecs, _ = scale_with_profile(lots, self.profile)
        ckpt = self.store.get_active_checkpoint()
        gate = arbitrate_acid_gate(vecs, ckpt.weights, ckpt.bias)
        acc = reduce_scaled_lots(
            vecs, ckpt.weights, ckpt.bias,
            profile_version=self.profile.profile_version, lot_weights=gate.lot_weight_map,
        )
        step = apply_accumulated_step(self.store, acc, "HOLD-REC", "idem-hold", 0, gate_result=gate)
        hold = self.store.record_batch_hold(
            "HOLD-REC", "idem-hold", step.profile_version, step.revision, "rmse_regression_exceeded(1.0)", "digest-x"
        )
        self.assertEqual(hold.status, "open")
        self.assertEqual(len(self.store.reconcile_snapshot().open_holds), 1)

        self.store.rollback_to_revision(0, reason="hold_driven_rollback")
        self.assertEqual(self.store.list_batch_holds(status="open"), ())
        self.assertEqual(self.store.list_batch_holds(status="superseded")[0].hold_id, hold.hold_id)

    def test_concurrent_rollback_readers_always_observe_consistent_snapshot(self) -> None:
        for b_idx in range(5):
            lots = build_synthetic_feedstock(14, seed=820 + b_idx, void_ratio=0.0)
            vecs, _ = scale_with_profile(lots, self.profile)
            ckpt = self.store.get_active_checkpoint()
            gate = arbitrate_acid_gate(vecs, ckpt.weights, ckpt.bias)
            acc = reduce_scaled_lots(
                vecs, ckpt.weights, ckpt.bias,
                profile_version=self.profile.profile_version, lot_weights=gate.lot_weight_map,
            )
            apply_accumulated_step(self.store, acc, f"CC{b_idx}", f"idem-cc{b_idx}", ckpt.revision, gate_result=gate)

        failures: list[str] = []
        stop = threading.Event()

        def writer() -> None:
            target = 0
            while not stop.is_set():
                current = self.store.get_active_checkpoint().revision
                self.store.rollback_to_revision(target, reason="race")
                target = current

        def reader() -> None:
            for _ in range(30):
                snap = self.store.reconcile_snapshot()
                audit = audit_snapshot_watermark(snap)
                if not audit.watermark_consistent:
                    failures.append(str(audit.audit_notes))
                    return
                if any(c.new_revision > snap.active_revision for c in snap.effective_commits):
                    failures.append("effective commit above watermark")
                    return

        threads = [threading.Thread(target=writer, daemon=True)] + [
            threading.Thread(target=reader, daemon=True) for _ in range(3)
        ]
        for t in threads:
            t.start()
        for t in threads[1:]:
            t.join(timeout=15)
        stop.set()
        threads[0].join(timeout=5)
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
