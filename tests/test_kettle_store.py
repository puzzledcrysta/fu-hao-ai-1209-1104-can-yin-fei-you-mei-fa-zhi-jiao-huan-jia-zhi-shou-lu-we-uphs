"""Unit tests for SQLite WAL persistence, optimistic locking, idempotency, and rollbacks."""

from __future__ import annotations

import os
import tempfile
import unittest

from biodiesel_yield_sync.kettle_store.contracts import (
    IsolatedLotRecord,
    OptimisticLockConflictError,
    ProfileVersionMismatchError,
    RevisionNotFoundError,
)
from biodiesel_yield_sync.kettle_store.service import DEFAULT_INITIAL_WEIGHTS, KettleStore


class TestKettleStore(unittest.TestCase):
    def test_idempotent_batch_commit_deduplication(self) -> None:
        store = KettleStore(":memory:")
        try:
            new_w = tuple(w + 0.05 for w in DEFAULT_INITIAL_WEIGHTS)
            ckpt1, replay1 = store.commit_checkpoint(
                idempotency_key="batch-key-100",
                batch_id="B-100",
                profile_version="ENZ-V1",
                expected_revision=0,
                new_weights=new_w,
                new_bias=86.2,
                lot_count=12,
                accepted_volume_l=3600.0,
                grad_norm=0.45,
            )
            ckpt2, replay2 = store.commit_checkpoint(
                idempotency_key="batch-key-100",
                batch_id="B-100",
                profile_version="ENZ-V1",
                expected_revision=0,
                new_weights=new_w,
                new_bias=86.2,
                lot_count=12,
                accepted_volume_l=3600.0,
                grad_norm=0.45,
            )
            self.assertFalse(replay1)
            self.assertTrue(replay2)
            self.assertEqual(ckpt1.revision, 1)
            self.assertEqual(ckpt2.revision, 1)
            self.assertEqual(store.get_active_checkpoint().total_lots, 12)
        finally:
            store.close()

    def test_optimistic_lock_conflict_and_rollback_quarantine(self) -> None:
        store = KettleStore(":memory:")
        try:
            w1 = tuple(w + 0.02 for w in DEFAULT_INITIAL_WEIGHTS)
            w2 = tuple(w + 0.04 for w in DEFAULT_INITIAL_WEIGHTS)
            ckpt1, _ = store.commit_checkpoint(
                "idem-r1", "B-R1", "ENZ-V1", 0, w1, 86.1, 8, 2400.0, 0.30
            )
            with self.assertRaises(OptimisticLockConflictError):
                store.commit_checkpoint(
                    "idem-stale", "B-STALE", "ENZ-V1", 0, w2, 86.3, 6, 1800.0, 0.25
                )

            ckpt2, _ = store.commit_checkpoint(
                "idem-r2", "B-R2", "ENZ-V1", ckpt1.revision, w2, 86.3, 6, 1800.0, 0.25
            )
            self.assertEqual(ckpt2.revision, 2)

            outcome = store.rollback_to_revision(1, reason="drift_guard")
            self.assertEqual(outcome.target_revision, 1)
            self.assertEqual(outcome.previous_revision, 2)
            self.assertEqual(outcome.invalidated_commits, 1)
            self.assertEqual(outcome.quarantined_count, 1)
            self.assertEqual(store.get_active_checkpoint().revision, 1)

            commits = {c.idempotency_key: c.status for c in store.list_commits()}
            self.assertEqual(commits["idem-r1"], "committed")
            self.assertEqual(commits["idem-r2"], "rolled_back")
            self.assertEqual(len(store.list_isolated_lots()), 1)
        finally:
            store.close()

    def test_file_backed_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "kettle_wal.sqlite3")
            store = KettleStore(db_path)
            try:
                self.assertEqual(store.journal_mode(), "wal")
                self.assertEqual(store.get_active_profile().profile_version, "ENZ-V1")
            finally:
                store.close()

    def test_profile_registration_switches_active_version_cleanly(self) -> None:
        store = KettleStore(":memory:")
        try:
            prof, ckpt = store.register_profile(
                profile_version="ENZ-V2",
                enzyme_lot_code="LIPASE-435-B",
                feature_centers=(4.0, 4.5, 3.0, 750.0, 41.0, 390.0),
                feature_scales=(2.0, 1.0, 1.0, 400.0, 3.5, 80.0),
                activate=True,
            )
            assert ckpt is not None
            self.assertTrue(prof.is_active)
            self.assertEqual(store.get_active_profile().profile_version, "ENZ-V2")
            self.assertEqual(store.get_active_checkpoint().revision, ckpt.revision)
            self.assertEqual(len(store.list_profiles()), 2)

            with self.assertRaises(ProfileVersionMismatchError):
                store.commit_checkpoint(
                    "idem-old-prof", "B-OLD", "ENZ-V1", ckpt.revision, DEFAULT_INITIAL_WEIGHTS, 86.0, 4, 900.0, 0.1
                )
        finally:
            store.close()

    def test_isolated_lots_persisted_atomically_with_commit(self) -> None:
        store = KettleStore(":memory:")
        try:
            iso = IsolatedLotRecord(
                isolation_id="ISO-TEST-001",
                kettle_id="KTL-03",
                feed_lot="WCO-HIGH-FFA",
                profile_version="ENZ-V1",
                reason_code="hard_ffa_saponification_risk",
                ffa_pct=16.8,
                water_ppm=950.0,
                created_at=1735689700,
            )
            store.commit_checkpoint(
                "idem-iso", "B-ISO", "ENZ-V1", 0, DEFAULT_INITIAL_WEIGHTS, 86.05, 5, 1500.0, 0.2, [iso]
            )
            stored = store.list_isolated_lots()
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0].feed_lot, "WCO-HIGH-FFA")
        finally:
            store.close()

    def test_rollback_unknown_revision_raises(self) -> None:
        store = KettleStore(":memory:")
        try:
            with self.assertRaises(RevisionNotFoundError):
                store.rollback_to_revision(999)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
