"""Waste cooking oil enzymatic transesterification FAME biodiesel yield sync engine."""

from biodiesel_yield_sync.acid_gate import AcidGatePolicy, arbitrate_acid_gate
from biodiesel_yield_sync.enzyme_scale import compute_feedstock_moments, scale_from_store, scale_with_profile
from biodiesel_yield_sync.ester_probe import (
    run_bounded_memory_bench,
    run_end_to_end_demo,
    run_fault_replay_suite,
    run_five_way_parity_probe,
)
from biodiesel_yield_sync.ester_step import StepConfig, apply_accumulated_step
from biodiesel_yield_sync.kettle_store import KettleStore
from biodiesel_yield_sync.lipid_batch import FeedstockLot, filter_window_and_mask, shard_by_kettle
from biodiesel_yield_sync.reactor_sum import merge_accumulators, reduce_kettle_shards, reduce_scaled_lots
from biodiesel_yield_sync.retest_desk import (
    adjudicate_retest,
    mask_pending_retest_vectors,
    register_pending_retest,
)
from biodiesel_yield_sync.yield_check import (
    audit_store_watermark,
    issue_release_verdict,
    reconcile_batch_update,
)

__version__ = "0.1.0"

__all__ = [
    "AcidGatePolicy",
    "FeedstockLot",
    "KettleStore",
    "StepConfig",
    "__version__",
    "adjudicate_retest",
    "apply_accumulated_step",
    "arbitrate_acid_gate",
    "audit_store_watermark",
    "compute_feedstock_moments",
    "filter_window_and_mask",
    "issue_release_verdict",
    "mask_pending_retest_vectors",
    "merge_accumulators",
    "reconcile_batch_update",
    "reduce_kettle_shards",
    "reduce_scaled_lots",
    "register_pending_retest",
    "run_bounded_memory_bench",
    "run_end_to_end_demo",
    "run_fault_replay_suite",
    "run_five_way_parity_probe",
    "scale_from_store",
    "scale_with_profile",
    "shard_by_kettle",
]
