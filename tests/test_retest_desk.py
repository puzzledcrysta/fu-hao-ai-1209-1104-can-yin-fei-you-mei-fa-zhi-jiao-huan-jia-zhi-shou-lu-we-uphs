"""Unit tests for pending retest registration, gradient masks, and reuse adjudication."""

from __future__ import annotations

import unittest

from biodiesel_yield_sync.enzyme_scale.service import scale_with_profile
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.service import build_synthetic_feedstock
from biodiesel_yield_sync.retest_desk.contracts import RetestDeskError
from biodiesel_yield_sync.retest_desk.service import (
    adjudicate_all_pending,
    adjudicate_retest,
    mask_pending_retest_vectors,
    register_pending_retest,
)


class TestRetestDesk(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KettleStore(":memory:")
        self.profile = self.store.get_active_profile()

    def tearDown(self) -> None:
        self.store.close()

    def _vectors(self, seed: int = 701, count: int = 18):
        lots = build_synthetic_feedstock(count=count, seed=seed, void_ratio=0.0, high_ffa_ratio=0.1)
        vecs, _ = scale_with_profile(lots, self.profile)
        return vecs

    def test_pending_ticket_is_masked_but_siblings_keep_flowing(self) -> None:
        vecs = self._vectors()
        target = vecs[0]
        ticket = register_pending_retest(
            self.store, target.kettle_id, target.feed_lot, target.batch_ts, "high_ffa_recheck"
        )
        self.assertEqual(ticket.status, "pending")

        # Re-registering the same lot is idempotent and returns the same ticket.
        again = register_pending_retest(
            self.store, target.kettle_id, target.feed_lot, target.batch_ts, "high_ffa_recheck"
        )
        self.assertEqual(again.ticket_id, ticket.ticket_id)
        self.assertEqual(len(self.store.list_retest_tickets(status="pending")), 1)

        eligible, excluded = mask_pending_retest_vectors(vecs, self.store)
        self.assertEqual(len(excluded), 1)
        self.assertEqual(excluded[0].canonical_key(), target.canonical_key())
        self.assertEqual(len(eligible), len(vecs) - 1)
        self.assertNotIn(target.canonical_key(), {v.canonical_key() for v in eligible})

    def test_retest_reusable_when_new_batches_advance_same_profile(self) -> None:
        vecs = self._vectors(seed=702)
        target = vecs[1]
        ticket = register_pending_retest(
            self.store, target.kettle_id, target.feed_lot, target.batch_ts, "recheck"
        )
        eligible, _ = mask_pending_retest_vectors(vecs, self.store)
        from biodiesel_yield_sync.acid_gate.service import arbitrate_acid_gate
        from biodiesel_yield_sync.reactor_sum.service import reduce_scaled_lots
        from biodiesel_yield_sync.ester_step.service import apply_accumulated_step

        ckpt = self.store.get_active_checkpoint()
        gate = arbitrate_acid_gate(eligible, ckpt.weights, ckpt.bias)
        acc = reduce_scaled_lots(
            eligible, ckpt.weights, ckpt.bias,
            profile_version=self.profile.profile_version, lot_weights=gate.lot_weight_map,
        )
        step = apply_accumulated_step(self.store, acc, "RT-NEW", "idem-rt-new", ckpt.revision, gate_result=gate)
        self.assertGreater(step.revision, ticket.registered_revision)

        verdict = adjudicate_retest(self.store, ticket.ticket_id)
        self.assertEqual(verdict.decision, "reusable")
        self.assertEqual(verdict.basis_code, "new_revision_committed_after_registration")
        stored = self.store.get_retest_ticket(ticket.ticket_id)
        assert stored is not None
        self.assertEqual(stored.status, "reusable")

    def test_retest_requires_rework_after_profile_switch(self) -> None:
        vecs = self._vectors(seed=703)
        target = vecs[2]
        ticket = register_pending_retest(
            self.store, target.kettle_id, target.feed_lot, target.batch_ts, "recheck"
        )
        self.store.register_profile(
            "ENZ-V2", "LOT-B", (4.0, 4.5, 3.2, 800.0, 42.0, 380.0),
            (2.5, 1.2, 1.1, 450.0, 4.0, 90.0), activate=True,
        )
        verdict = adjudicate_retest(self.store, ticket.ticket_id)
        self.assertEqual(verdict.decision, "rework_required")
        self.assertEqual(verdict.basis_code, "active_profile_switched")

    def test_rollback_reopens_adjudicated_ticket_and_baseline_ticket_survives(self) -> None:
        from biodiesel_yield_sync.acid_gate.service import arbitrate_acid_gate
        from biodiesel_yield_sync.ester_step.service import apply_accumulated_step
        from biodiesel_yield_sync.reactor_sum.service import reduce_scaled_lots

        vecs = self._vectors(seed=704, count=24)
        target = vecs[3]
        ticket = register_pending_retest(
            self.store, target.kettle_id, target.feed_lot, target.batch_ts, "recheck"
        )
        self.assertEqual(ticket.registered_revision, 0)

        eligible, _ = mask_pending_retest_vectors(vecs, self.store)
        ckpt0 = self.store.get_active_checkpoint()
        gate = arbitrate_acid_gate(eligible, ckpt0.weights, ckpt0.bias)
        acc = reduce_scaled_lots(
            eligible, ckpt0.weights, ckpt0.bias,
            profile_version=self.profile.profile_version, lot_weights=gate.lot_weight_map,
        )
        step1 = apply_accumulated_step(self.store, acc, "RT-R1", "idem-rt-r1", 0, gate_result=gate)

        # Baseline-anchored ticket remains reusable after a same-profile commit advances the revision.
        verdict1 = adjudicate_retest(self.store, ticket.ticket_id)
        self.assertEqual(verdict1.decision, "reusable")
        self.assertEqual(verdict1.active_revision, step1.revision)

        # Rolling back below the adjudicated revision reopens the ticket automatically.
        self.store.rollback_to_revision(0, reason="lineage_reset")
        reopened = self.store.get_retest_ticket(ticket.ticket_id)
        assert reopened is not None
        self.assertEqual(reopened.status, "pending")
        self.assertIsNone(reopened.adjudicated_revision)

        verdict2 = adjudicate_retest(self.store, ticket.ticket_id)
        self.assertEqual(verdict2.decision, "reusable")
        self.assertEqual(verdict2.basis_code, "same_profile_and_revision_lineage")

    def test_unknown_ticket_and_invalid_identifiers_raise(self) -> None:
        with self.assertRaises(RetestDeskError):
            adjudicate_retest(self.store, "RT-MISSING")
        with self.assertRaises(RetestDeskError):
            register_pending_retest(self.store, "  ", "WCO-X", 1, "bad")

    def test_adjudicate_all_pending_sweep(self) -> None:
        vecs = self._vectors(seed=705, count=12)
        for vec in vecs[:3]:
            register_pending_retest(self.store, vec.kettle_id, vec.feed_lot, vec.batch_ts, "bulk_recheck")
        verdicts = adjudicate_all_pending(self.store)
        self.assertEqual(len(verdicts), 3)
        self.assertTrue(all(v.decision == "reusable" for v in verdicts))
        self.assertEqual(len(self.store.list_retest_tickets(status="pending")), 0)


if __name__ == "__main__":
    unittest.main()
