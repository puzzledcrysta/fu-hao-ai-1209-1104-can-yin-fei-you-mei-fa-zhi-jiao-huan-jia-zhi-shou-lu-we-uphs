"""Unit tests for feedstock batch slicing, kettle sharding, and void-slot masking."""

from __future__ import annotations

import unittest

from biodiesel_yield_sync.lipid_batch.contracts import FeedstockLot, LipidBatchError
from biodiesel_yield_sync.lipid_batch.service import (
    build_synthetic_feedstock,
    filter_window_and_mask,
    pad_to_micro_multiple,
    parse_feedstock_lots,
    shard_by_kettle,
    slice_micro_batches,
)


def _sample_lot(
    kettle_id: str = "KTL-01",
    feed_lot: str = "WCO-001",
    batch_ts: int = 1735689600,
    is_void_slot: bool = False,
    volume_l: float = 320.0,
) -> FeedstockLot:
    return FeedstockLot(
        kettle_id=kettle_id,
        feed_lot=feed_lot,
        free_fatty_acid_pct=4.5,
        methanol_molar_ratio=4.6,
        lipase_dosage_wt=3.2,
        water_content_ppm=780.0,
        reactor_temp_c=42.0,
        agitation_rpm=380.0,
        fame_yield_pct=86.4,
        lot_volume_l=volume_l,
        is_void_slot=is_void_slot,
        batch_ts=batch_ts,
    )


class TestLipidBatch(unittest.TestCase):
    def test_void_slot_and_future_cutoff_isolation(self) -> None:
        cutoff = 1735690000
        lots = [
            _sample_lot("KTL-01", "WCO-1", batch_ts=cutoff - 200),
            _sample_lot("KTL-02", "WCO-VOID", batch_ts=cutoff - 100, is_void_slot=True, volume_l=9999.0),
            _sample_lot("KTL-01", "WCO-FUTURE", batch_ts=cutoff + 50),
            _sample_lot("KTL-03", "WCO-STALE", batch_ts=cutoff - 900),
            _sample_lot("KTL-02", "WCO-2", batch_ts=cutoff),
        ]
        valid, summary = filter_window_and_mask(lots, cutoff_ts=cutoff, min_ts=cutoff - 500)
        self.assertEqual([item.feed_lot for item in valid], ["WCO-1", "WCO-2"])
        self.assertEqual(summary.void_masked_count, 1)
        self.assertEqual(summary.future_trimmed_count, 1)
        self.assertEqual(summary.stale_trimmed_count, 1)
        self.assertEqual(summary.accepted_count, 2)

    def test_pad_to_micro_multiple_appends_void_slots_only(self) -> None:
        lots = [_sample_lot("KTL-01", f"WCO-{i}", batch_ts=100 + i) for i in range(5)]
        padded = pad_to_micro_multiple(lots, micro_size=4, template_ts=200)
        self.assertEqual(len(padded), 8)
        self.assertEqual(sum(1 for item in padded if not item.is_void_slot), 5)
        self.assertEqual(sum(1 for item in padded if item.is_void_slot), 3)
        self.assertTrue(all(item.is_void_slot for item in padded[5:]))

    def test_slice_micro_batches_with_tail_padding(self) -> None:
        lots = [_sample_lot("KTL-01", f"WCO-{i}", batch_ts=1000 + i) for i in range(7)]
        slices = slice_micro_batches(lots, micro_size=3, cutoff_ts=1005, pad_tail=True)
        self.assertEqual(len(slices), 2)
        self.assertEqual(slices[0].active_count, 3)
        self.assertEqual(slices[0].void_count, 0)
        self.assertEqual(slices[1].active_count, 3)
        self.assertEqual(slices[1].void_count, 0)

        slices_padded = slice_micro_batches(lots, micro_size=4, cutoff_ts=1005, pad_tail=True)
        self.assertEqual(len(slices_padded), 2)
        self.assertEqual(slices_padded[1].active_count, 2)
        self.assertEqual(slices_padded[1].void_count, 2)

    def test_shard_by_kettle_orders_deterministically(self) -> None:
        lots = [
            _sample_lot("KTL-02", "WCO-B", batch_ts=20, volume_l=300.0),
            _sample_lot("KTL-01", "WCO-C", batch_ts=30, volume_l=250.0),
            _sample_lot("KTL-02", "WCO-A", batch_ts=10, volume_l=150.0),
            _sample_lot("KTL-01", "WCO-VOID", batch_ts=15, is_void_slot=True, volume_l=9999.0),
        ]
        shards = shard_by_kettle(lots, cutoff_ts=30)
        self.assertEqual([s.kettle_id for s in shards], ["KTL-01", "KTL-02"])
        self.assertEqual(shards[0].active_count, 1)
        self.assertEqual(shards[0].void_count, 1)
        self.assertAlmostEqual(shards[0].total_volume_l, 250.0)
        self.assertEqual([l.feed_lot for l in shards[1].lots], ["WCO-A", "WCO-B"])
        self.assertAlmostEqual(shards[1].total_volume_l, 450.0)

    def test_parse_feedstock_lots_and_invalid_payload(self) -> None:
        raw = [_sample_lot("KTL-04", "WCO-99").to_dict()]
        parsed = parse_feedstock_lots(raw)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].kettle_id, "KTL-04")

        with self.assertRaises(LipidBatchError):
            parse_feedstock_lots([{"kettle_id": "KTL-04"}])

    def test_build_synthetic_feedstock_is_reproducible(self) -> None:
        batch_a = build_synthetic_feedstock(count=25, seed=77, water_offset_ppm=50000.0)
        batch_b = build_synthetic_feedstock(count=25, seed=77, water_offset_ppm=50000.0)
        self.assertEqual(batch_a, batch_b)
        self.assertTrue(any(item.water_content_ppm >= 50000.0 for item in batch_a if not item.is_void_slot))


if __name__ == "__main__":
    unittest.main()
