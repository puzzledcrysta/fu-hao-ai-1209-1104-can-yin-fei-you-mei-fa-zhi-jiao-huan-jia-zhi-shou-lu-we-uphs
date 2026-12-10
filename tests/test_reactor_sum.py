"""Unit tests for deterministic fixed-point multi-kettle gradient reduction."""

from __future__ import annotations

import random
import unittest

from biodiesel_yield_sync.enzyme_scale.service import scale_with_profile
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.service import build_synthetic_feedstock, slice_micro_batches
from biodiesel_yield_sync.reactor_sum.contracts import ReactorSumError
from biodiesel_yield_sync.reactor_sum.service import (
    empty_accumulator,
    merge_accumulators,
    predict_fame_yield,
    reduce_kettle_shards,
    reduce_scaled_lots,
    summarize_reduction,
)


class TestReactorSum(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KettleStore(":memory:")
        self.profile = self.store.get_active_profile()
        self.ckpt = self.store.get_active_checkpoint()
        self.lots = build_synthetic_feedstock(count=42, seed=55, void_ratio=0.12)
        self.vectors, _ = scale_with_profile(self.lots, self.profile)

    def tearDown(self) -> None:
        self.store.close()

    def test_single_micro_full_batch_gradient_parity(self) -> None:
        full_acc = reduce_scaled_lots(self.vectors, self.ckpt.weights, self.ckpt.bias)

        single_accs = [
            reduce_scaled_lots([vec], self.ckpt.weights, self.ckpt.bias)
            for vec in self.vectors
        ]
        single_merged = merge_accumulators(single_accs)

        slices = slice_micro_batches(self.lots, micro_size=7, pad_tail=True)
        micro_accs = []
        for sl in slices:
            vecs, _ = scale_with_profile(sl.lots, self.profile)
            micro_accs.append(
                reduce_scaled_lots(vecs, self.ckpt.weights, self.ckpt.bias, profile_version=self.profile.profile_version)
            )
        micro_merged = merge_accumulators(micro_accs)

        self.assertEqual(full_acc.grad_ticks, single_merged.grad_ticks)
        self.assertEqual(full_acc.grad_ticks, micro_merged.grad_ticks)
        self.assertEqual(full_acc.bias_grad_tick, micro_merged.bias_grad_tick)
        self.assertEqual(full_acc.deterministic_digest(), single_merged.deterministic_digest())
        self.assertEqual(full_acc.deterministic_digest(), micro_merged.deterministic_digest())

    def test_shuffled_and_kettle_sharded_reduction_parity(self) -> None:
        ref = reduce_scaled_lots(self.vectors, self.ckpt.weights, self.ckpt.bias)
        shuffled = list(self.vectors)
        random.Random(909).shuffle(shuffled)
        shuf_acc = reduce_scaled_lots(shuffled, self.ckpt.weights, self.ckpt.bias)
        sharded_acc, per_kettle = reduce_kettle_shards(shuffled, self.ckpt.weights, self.ckpt.bias)

        self.assertGreaterEqual(len(per_kettle), 3)
        self.assertEqual(ref.deterministic_digest(), shuf_acc.deterministic_digest())
        self.assertEqual(ref.deterministic_digest(), sharded_acc.deterministic_digest())
        self.assertEqual(ref.mean_gradients(), sharded_acc.mean_gradients())

    def test_zero_weight_lot_mask_contributes_zero(self) -> None:
        subset_key = self.vectors[0].canonical_key()
        lot_weights = {v.canonical_key(): (0.0 if v.canonical_key() == subset_key else 1.0) for v in self.vectors}
        masked_acc = reduce_scaled_lots(self.vectors, self.ckpt.weights, self.ckpt.bias, lot_weights=lot_weights)
        direct_acc = reduce_scaled_lots(self.vectors[1:], self.ckpt.weights, self.ckpt.bias)
        self.assertEqual(masked_acc.deterministic_digest(), direct_acc.deterministic_digest())

    def test_cross_profile_merge_is_rejected(self) -> None:
        acc_v1 = empty_accumulator("ENZ-V1")
        acc_v2 = empty_accumulator("ENZ-V2")
        with self.assertRaises(ReactorSumError):
            merge_accumulators([acc_v1, acc_v2])

    def test_predict_fame_yield_and_dimension_guard(self) -> None:
        pred = predict_fame_yield([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], self.ckpt.weights, self.ckpt.bias)
        self.assertAlmostEqual(pred, self.ckpt.bias + self.ckpt.weights[0], places=12)
        with self.assertRaises(ReactorSumError):
            predict_fame_yield([1.0, 2.0], self.ckpt.weights, self.ckpt.bias)

    def test_summarize_reduction_report_fields(self) -> None:
        acc = reduce_scaled_lots(self.vectors, self.ckpt.weights, self.ckpt.bias)
        report = summarize_reduction(acc, shard_count=6)
        data = report.to_dict()
        self.assertEqual(data["profile_version"], "ENZ-V1")
        self.assertEqual(data["shard_count"], 6)
        self.assertEqual(data["active_lot_count"], len(self.vectors))
        self.assertGreater(data["weighted_rmse"], 0.0)


if __name__ == "__main__":
    unittest.main()
