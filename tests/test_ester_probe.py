"""Unit tests for five-way parity fuzzing, fault replay suite, and bounded-memory bench."""

from __future__ import annotations

import unittest

from biodiesel_yield_sync.ester_probe.service import (
    run_bounded_memory_bench,
    run_end_to_end_demo,
    run_fault_replay_suite,
    run_five_way_parity_probe,
    run_release_verdict_order_invariant_probe,
    run_retest_adjudication_replay,
    run_snapshot_concurrency_replay,
)

# Same tracemalloc ceiling enforced inside BenchReport; the new tables must not inflate it.
MEMORY_BUDGET_KIB = 32768.0


class TestEsterProbe(unittest.TestCase):
    def test_five_way_equivalence_under_shuffle_and_kettle_shards(self) -> None:
        report = run_five_way_parity_probe(
            sample_count=60,
            micro_size=7,
            seed=404,
            water_offset_ppm=2_000_000.0,
        )
        self.assertTrue(report.all_passed)
        self.assertTrue(report.digests_match)
        self.assertEqual(report.max_grad_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(len(report.mode_digests), 5)

    def test_five_way_parity_across_multiple_micro_batch_sizes(self) -> None:
        r3 = run_five_way_parity_probe(sample_count=45, micro_size=3, seed=405)
        r13 = run_five_way_parity_probe(sample_count=45, micro_size=13, seed=405)
        self.assertTrue(r3.all_passed)
        self.assertTrue(r13.all_passed)
        self.assertEqual(r3.mode_digests["full_batch"], r13.mode_digests["micro_batch"])

    def test_fault_replay_suite_passes_all_guards(self) -> None:
        report = run_fault_replay_suite(seed=504)
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.optimistic_lock_rejected)
        self.assertTrue(report.stale_profile_rejected)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.rollback_isolated_verified)
        self.assertTrue(report.watermark_consistent)
        self.assertTrue(report.retest_adjudication_verified)
        self.assertTrue(report.snapshot_concurrency_verified)
        self.assertTrue(report.release_verdict_order_invariant)
        self.assertTrue(report.all_passed)

    def test_retest_adjudication_replay_guards(self) -> None:
        replay = run_retest_adjudication_replay(seed=515)
        self.assertTrue(replay["all_passed"])
        self.assertTrue(replay["masked_from_gradient"])
        self.assertTrue(replay["sibling_kettles_unblocked"])
        self.assertTrue(replay["reusable_after_new_batch"])
        self.assertTrue(replay["reopened_after_rollback"])
        self.assertTrue(replay["rework_after_profile_switch"])

    def test_snapshot_concurrency_replay_never_mixes_versions(self) -> None:
        replay = run_snapshot_concurrency_replay(rollback_rounds=20)
        self.assertTrue(replay["all_passed"])
        self.assertEqual(replay["errors"], [])

    def test_release_verdict_order_invariant_probe(self) -> None:
        replay = run_release_verdict_order_invariant_probe(seed=625)
        self.assertTrue(replay["all_passed"])
        self.assertTrue(replay["digests_match"])
        self.assertTrue(replay["verdict_digests_match"])
        self.assertTrue(replay["parameters_match"])

    def test_bounded_memory_bench_completes_within_budget(self) -> None:
        report = run_bounded_memory_bench(items=40, batches=5, seed=604)
        self.assertEqual(report.batches, 5)
        self.assertGreater(report.active_lots_processed, 25)
        self.assertGreater(report.throughput_lots_per_sec, 0.0)
        self.assertTrue(report.bounded_memory_ok)
        payload = report.to_dict()
        self.assertIn("peak_memory_kib", payload)

    def test_default_scale_bench_holds_existing_time_and_memory_budget(self) -> None:
        report = run_bounded_memory_bench(items=600, batches=30, seed=304)
        self.assertTrue(report.bounded_memory_ok)
        self.assertLess(report.peak_memory_kib, MEMORY_BUDGET_KIB)
        # O(N) per-item footprint must stay bounded instead of scaling with batch history.
        self.assertLess(report.memory_per_item_bytes, 4096.0)
        self.assertGreater(report.throughput_lots_per_sec, 0.0)
        self.assertLess(report.total_elapsed_ms, 30_000.0)

    def test_end_to_end_demo_returns_aligned_reconciliation(self) -> None:
        result = run_end_to_end_demo(db_path=":memory:", seed=1104)
        self.assertEqual(result["service"], "biodiesel_yield_sync")
        self.assertEqual(result["profile_version"], "ENZ-V1")
        self.assertEqual(result["step"]["revision"], 1)
        self.assertTrue(result["watermark"]["watermark_consistent"])

    def test_parity_report_serialization_contract(self) -> None:
        report = run_five_way_parity_probe(sample_count=30, micro_size=5, seed=704)
        data = report.to_dict()
        self.assertEqual(data["sample_count"], 30)
        self.assertIn("kettle_sharded", data["mode_digests"])
        self.assertTrue(data["all_passed"])


if __name__ == "__main__":
    unittest.main()
