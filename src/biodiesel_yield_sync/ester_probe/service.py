"""Five-way parity fuzzer, version-switch rollback replay, and bounded-memory bench."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Any

from biodiesel_yield_sync.acid_gate.service import arbitrate_acid_gate, summarize_gate_result
from biodiesel_yield_sync.enzyme_scale.service import scale_with_profile
from biodiesel_yield_sync.ester_probe.contracts import BenchReport, FaultReplayReport, FiveWayParityReport
from biodiesel_yield_sync.ester_step.contracts import StepConfig
from biodiesel_yield_sync.ester_step.service import apply_accumulated_step, compute_next_parameters
from biodiesel_yield_sync.kettle_store.contracts import (
    OptimisticLockConflictError,
    ProfileVersionMismatchError,
)
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.service import (
    build_synthetic_feedstock,
    filter_window_and_mask,
    shard_by_kettle,
    slice_micro_batches,
)
from biodiesel_yield_sync.reactor_sum.service import (
    merge_accumulators,
    reduce_scaled_lots,
    summarize_reduction,
)
from biodiesel_yield_sync.yield_check.service import audit_store_watermark, reconcile_batch_update


def run_five_way_parity_probe(
    sample_count: int = 72,
    micro_size: int = 11,
    seed: int = 104,
    water_offset_ppm: float = 1_000_000.0,
) -> FiveWayParityReport:
    """Verify exact equivalence across single, micro-batch, full-batch, shuffled, and sharded modes."""
    store = KettleStore(":memory:")
    try:
        profile = store.get_active_profile()
        ckpt = store.get_active_checkpoint()
        ver = profile.profile_version
        raw_lots = build_synthetic_feedstock(
            count=sample_count, seed=seed, void_ratio=0.14, high_ffa_ratio=0.05, water_offset_ppm=water_offset_ppm
        )
        cutoff_ts = raw_lots[-1].batch_ts
        valid_lots, win_summary = filter_window_and_mask(raw_lots, cutoff_ts=cutoff_ts)

        def _scale_reduce(chunk: Any) -> Any:
            vecs, _ = scale_with_profile(chunk, profile, water_baseline_offset=water_offset_ppm)
            return reduce_scaled_lots(vecs, ckpt.weights, ckpt.bias, profile_version=ver)

        full_acc = _scale_reduce(raw_lots)
        single_acc = merge_accumulators([_scale_reduce([lot]) for lot in raw_lots])
        micro_slices = slice_micro_batches(raw_lots, micro_size=micro_size, cutoff_ts=cutoff_ts, pad_tail=True)
        micro_acc = merge_accumulators([_scale_reduce(sl.lots) for sl in micro_slices])
        shuffled = list(raw_lots)
        random.Random(seed + 777).shuffle(shuffled)
        shuffled_acc = _scale_reduce(shuffled)
        shards = shard_by_kettle(raw_lots, cutoff_ts=cutoff_ts)
        sharded_acc = merge_accumulators([_scale_reduce(sh.lots) for sh in shards])

        modes = {
            "single_sample": single_acc,
            "micro_batch": micro_acc,
            "full_batch": full_acc,
            "shuffled": shuffled_acc,
            "kettle_sharded": sharded_acc,
        }
        ref_grads, ref_bias = full_acc.mean_gradients(), full_acc.mean_bias_gradient()
        ref_w, ref_nb, *_ = compute_next_parameters(ckpt, full_acc, profile)
        max_gd = max_bd = max_wd = 0.0
        digests: dict[str, str] = {}

        for name, acc in modes.items():
            digests[name] = acc.deterministic_digest()
            max_gd = max(max_gd, *(abs(a - b) for a, b in zip(ref_grads, acc.mean_gradients())))
            max_bd = max(max_bd, abs(ref_bias - acc.mean_bias_gradient()))
            nw, nb, *_ = compute_next_parameters(ckpt, acc, profile)
            max_wd = max(max_wd, abs(ref_nb - nb), *(abs(a - b) for a, b in zip(ref_w, nw)))

        digests_ok = len(set(digests.values())) == 1
        passed = digests_ok and max_gd <= 1e-12 and max_bd <= 1e-12 and max_wd <= 1e-12 and full_acc.active_lot_count == len(valid_lots)
        return FiveWayParityReport(
            ver, sample_count, full_acc.active_lot_count, win_summary.void_masked_count,
            max_gd, max_bd, max_wd, digests_ok, passed, digests,
        )
    finally:
        store.close()


def run_fault_replay_suite(seed: int = 204) -> FaultReplayReport:
    """Replay parity, optimistic-lock conflicts, stale-profile switches, and rollbacks."""
    parity = run_five_way_parity_probe(sample_count=42, micro_size=9, seed=seed)
    store = KettleStore(":memory:")
    try:
        v1 = store.get_active_profile()
        rev0 = store.get_active_checkpoint()
        lots_a = build_synthetic_feedstock(count=24, seed=seed + 1, void_ratio=0.1, high_ffa_ratio=0.1)
        vecs_a, _ = scale_with_profile(lots_a, v1)
        gate_a = arbitrate_acid_gate(vecs_a, rev0.weights, rev0.bias)
        acc_a = reduce_scaled_lots(vecs_a, rev0.weights, rev0.bias, v1.profile_version, gate_a.lot_weight_map)

        step1 = apply_accumulated_step(store, acc_a, "FAULT-B1", "idem-fault-b1", 0, gate_result=gate_a)
        step1_dup = apply_accumulated_step(store, acc_a, "FAULT-B1", "idem-fault-b1", 0, gate_result=gate_a)
        idempotent_ok = step1_dup.idempotent_replay and step1_dup.revision == step1.revision

        lock_rejected = False
        try:
            apply_accumulated_step(store, acc_a, "FAULT-CONFLICT", "idem-conflict", expected_revision=0)
        except OptimisticLockConflictError:
            lock_rejected = True

        v2, v2_ckpt = store.register_profile(
            "ENZ-V2", "LIPASE-435-LOTB", (4.0, 4.6, 3.4, 750.0, 41.5, 390.0), (2.2, 1.1, 1.0, 400.0, 3.8, 85.0), 0.02, True
        )
        assert v2_ckpt is not None
        stale_rejected = False
        try:
            apply_accumulated_step(store, acc_a, "FAULT-STALE-V1", "idem-stale-v1", v2_ckpt.revision)
        except ProfileVersionMismatchError:
            stale_rejected = True

        lots_b = build_synthetic_feedstock(count=20, seed=seed + 2, void_ratio=0.08, high_ffa_ratio=0.05)
        vecs_b, _ = scale_with_profile(lots_b, v2)
        gate_b = arbitrate_acid_gate(vecs_b, v2_ckpt.weights, v2_ckpt.bias)
        acc_b = reduce_scaled_lots(vecs_b, v2_ckpt.weights, v2_ckpt.bias, v2.profile_version, gate_b.lot_weight_map)
        apply_accumulated_step(store, acc_b, "FAULT-V2-B1", "idem-v2-b1", v2_ckpt.revision, gate_result=gate_b)

        rb = store.rollback_to_revision(step1.revision, reason="enzyme_lot_degradation")
        watermark = audit_store_watermark(store)
        rb_ok = (
            rb.active_checkpoint.revision == step1.revision
            and rb.active_checkpoint.profile_version == "ENZ-V1"
            and rb.invalidated_commits >= 1
            and store.get_active_profile().profile_version == "ENZ-V1"
        )
        all_ok = parity.all_passed and lock_rejected and stale_rejected and idempotent_ok and rb_ok and watermark.watermark_consistent
        return FaultReplayReport(
            parity.all_passed, lock_rejected, stale_rejected, idempotent_ok, rb_ok, watermark.watermark_consistent, all_ok,
            {"parity": parity.to_dict(), "rollback_invalidated_commits": rb.invalidated_commits, "watermark": watermark.to_dict()},
        )
    finally:
        store.close()


def run_bounded_memory_bench(items: int = 600, batches: int = 30, seed: int = 304) -> BenchReport:
    """Measure O(N) throughput, P95 batch latency, and tracemalloc peak memory budget."""
    safe_batches = max(1, int(batches))
    safe_items = max(safe_batches, int(items))
    per_batch = max(1, safe_items // safe_batches)

    store = KettleStore(":memory:")
    latencies_ms: list[float] = []
    active_processed = 0
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    t_start = time.perf_counter()
    try:
        profile = store.get_active_profile()
        cfg = StepConfig()
        for b_idx in range(safe_batches):
            t0 = time.perf_counter()
            lots = build_synthetic_feedstock(per_batch, seed + b_idx, 1735689600 + b_idx * 3600, 0.05, 0.04)
            ckpt = store.get_active_checkpoint()
            vecs, _ = scale_with_profile(lots, profile)
            gate = arbitrate_acid_gate(vecs, ckpt.weights, ckpt.bias)
            acc = reduce_scaled_lots(vecs, ckpt.weights, ckpt.bias, profile.profile_version, gate.lot_weight_map)
            if acc.active_lot_count > 0:
                apply_accumulated_step(store, acc, f"BENCH-{b_idx:04d}", f"bench-idem-{b_idx:04d}", ckpt.revision, cfg, gate)
                active_processed += acc.active_lot_count
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
        store.close()

    sorted_lat = sorted(latencies_ms)
    p50 = sorted_lat[len(sorted_lat) // 2]
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))]
    throughput = (active_processed / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0
    peak_kib = peak_bytes / 1024.0
    return BenchReport(
        safe_items, safe_batches, active_processed, total_ms, p50, p95, throughput,
        peak_kib, peak_bytes / max(1, safe_items), peak_kib < 32768.0,
    )


def run_end_to_end_demo(db_path: str = ":memory:", seed: int = 1104) -> dict[str, Any]:
    """Execute a complete enzymatic transesterification micro-batch sync and reconciliation demo."""
    store = KettleStore(db_path)
    try:
        profile = store.get_active_profile()
        pre_ckpt = store.get_active_checkpoint()
        lots = build_synthetic_feedstock(count=48, seed=seed, void_ratio=0.10, high_ffa_ratio=0.12)
        vecs, scale_diag = scale_with_profile(lots, profile)
        gate = arbitrate_acid_gate(vecs, pre_ckpt.weights, pre_ckpt.bias)
        acc = reduce_scaled_lots(vecs, pre_ckpt.weights, pre_ckpt.bias, profile.profile_version, gate.lot_weight_map)
        step = apply_accumulated_step(
            store, acc, "DEMO-BATCH-001", f"demo-idem-{pre_ckpt.revision}", pre_ckpt.revision, gate_result=gate
        )
        reconcile = reconcile_batch_update("DEMO-BATCH-001", vecs, pre_ckpt, step.checkpoint, gate_result=gate)
        return {
            "service": "biodiesel_yield_sync",
            "profile_version": profile.profile_version,
            "scaling": scale_diag.to_dict(),
            "acid_gate": summarize_gate_result(gate),
            "reduction": summarize_reduction(acc, len(gate.kettle_summaries)).to_dict(),
            "step": step.to_dict(),
            "reconciliation": reconcile.to_dict(),
            "watermark": audit_store_watermark(store).to_dict(),
        }
    finally:
        store.close()
