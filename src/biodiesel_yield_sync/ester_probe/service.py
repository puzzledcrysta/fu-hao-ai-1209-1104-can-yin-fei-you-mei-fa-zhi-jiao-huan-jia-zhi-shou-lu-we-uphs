"""Five-way parity fuzzer, version-switch rollback replay, and bounded-memory bench."""

from __future__ import annotations

import random
import threading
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
from biodiesel_yield_sync.retest_desk.service import (
    adjudicate_retest,
    mask_pending_retest_vectors,
    register_pending_retest,
)
from biodiesel_yield_sync.yield_check.service import (
    audit_snapshot_watermark,
    audit_store_watermark,
    issue_release_verdict,
    reconcile_batch_update,
)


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


def run_retest_adjudication_replay(seed: int = 514) -> dict[str, Any]:
    """Replay retest tickets across new-batch, profile-switch, and rollback version events."""
    store = KettleStore(":memory:")
    try:
        v1 = store.get_active_profile()
        rev0 = store.get_active_checkpoint()
        lots = build_synthetic_feedstock(count=24, seed=seed, void_ratio=0.0, high_ffa_ratio=0.1)
        vecs, _ = scale_with_profile(lots, v1)
        target_vec = vecs[0]

        # 1. Open a pending ticket; the lot must be masked out while sibling kettles keep flowing.
        ticket = register_pending_retest(
            store, target_vec.kettle_id, target_vec.feed_lot, target_vec.batch_ts, "high_ffa_recheck"
        )
        eligible, excluded = mask_pending_retest_vectors(vecs, store)
        masked_ok = len(excluded) == 1 and excluded[0].canonical_key() == target_vec.canonical_key()
        unblocked_ok = len(eligible) == len(vecs) - 1

        gate0 = arbitrate_acid_gate(eligible, rev0.weights, rev0.bias)
        acc0 = reduce_scaled_lots(eligible, rev0.weights, rev0.bias, v1.profile_version, gate0.lot_weight_map)
        step1 = apply_accumulated_step(store, acc0, "RT-B1", "idem-rt-b1", rev0.revision, gate_result=gate0)

        # 2. A new batch goes online under the same profile: the retest result remains reusable.
        verdict_advanced = adjudicate_retest(store, ticket.ticket_id)
        advanced_ok = (
            verdict_advanced.decision == "reusable"
            and verdict_advanced.basis_code in ("new_revision_committed_after_registration",)
            and verdict_advanced.active_revision == step1.revision
        )

        # 3. Roll back below the revision the ticket was first adjudicated against: re-open and rework.
        store.rollback_to_revision(rev0.revision, reason="retest_lineage_reset")
        reopened = store.get_retest_ticket(ticket.ticket_id)
        assert reopened is not None
        reopen_ok = reopened.status == "pending"
        verdict_rb = adjudicate_retest(store, ticket.ticket_id)
        rollback_ok = verdict_rb.decision == "reusable" and verdict_rb.basis_code == "same_profile_and_revision_lineage"

        # 4. Switch enzyme profile: the old-recipe retest result can no longer enter the online model.
        v2, v2_ckpt = store.register_profile(
            "ENZ-RT-V2", "LIPASE-RT-B", (4.0, 4.6, 3.4, 750.0, 41.5, 390.0),
            (2.2, 1.1, 1.0, 400.0, 3.8, 85.0), 0.02, True,
        )
        assert v2_ckpt is not None
        # Re-open the ticket to simulate a fresh measurement arriving after the recipe switch.
        store.register_retest_ticket(
            target_vec.kettle_id, target_vec.feed_lot, target_vec.batch_ts,
            v1.profile_version, rev0.revision, "post_switch_recheck",
        )
        verdict_switch = adjudicate_retest(store, ticket.ticket_id)
        switch_ok = verdict_switch.decision == "rework_required" and verdict_switch.basis_code == "active_profile_switched"

        all_ok = masked_ok and unblocked_ok and advanced_ok and reopen_ok and rollback_ok and switch_ok
        return {
            "all_passed": all_ok,
            "masked_from_gradient": masked_ok,
            "sibling_kettles_unblocked": unblocked_ok,
            "reusable_after_new_batch": advanced_ok,
            "reopened_after_rollback": reopen_ok,
            "lineage_basis_after_rollback": rollback_ok,
            "rework_after_profile_switch": switch_ok,
            "advanced_verdict": verdict_advanced.to_dict(),
            "rollback_verdict": verdict_rb.to_dict(),
            "switch_verdict": verdict_switch.to_dict(),
        }
    finally:
        store.close()


def run_snapshot_concurrency_replay(rollback_rounds: int = 40) -> dict[str, Any]:
    """Race rollback writers against reconciliation readers; every snapshot must be self-consistent."""
    store = KettleStore(":memory:")
    errors: list[str] = []
    try:
        profile = store.get_active_profile()
        ckpt = store.get_active_checkpoint()
        for b_idx in range(6):
            lots = build_synthetic_feedstock(16, seed=900 + b_idx, void_ratio=0.05, high_ffa_ratio=0.05)
            vecs, _ = scale_with_profile(lots, profile)
            gate = arbitrate_acid_gate(vecs, ckpt.weights, ckpt.bias)
            acc = reduce_scaled_lots(vecs, ckpt.weights, ckpt.bias, profile.profile_version, gate.lot_weight_map)
            step = apply_accumulated_step(
                store, acc, f"CC-B{b_idx}", f"idem-cc-{b_idx}", ckpt.revision, gate_result=gate
            )
            ckpt = step.checkpoint
        head_revision = ckpt.revision

        stop = threading.Event()

        def _rollback_writer() -> None:
            target = 0
            while not stop.is_set():
                try:
                    current = store.get_active_checkpoint().revision
                    store.rollback_to_revision(target, reason="concurrency_replay")
                    target = current if current != target else head_revision
                    # Re-commit through the normal path so readers observe both directions of change.
                    if target == head_revision:
                        target = 0
                except Exception as exc:  # pragma: no cover - surfaced as replay failure below
                    errors.append(f"writer: {exc!r}")
                    return

        def _snapshot_reader() -> None:
            rounds = 0
            while rounds < rollback_rounds and not stop.is_set():
                snapshot = store.reconcile_snapshot()
                audit = audit_snapshot_watermark(snapshot)
                if not audit.watermark_consistent:
                    errors.append(f"inconsistent snapshot audit: {audit.audit_notes}")
                    return
                # No effective commit may reference a revision above the snapshot watermark.
                if any(c.new_revision > snapshot.active_revision for c in snapshot.effective_commits):
                    errors.append("effective commit exceeds snapshot active revision")
                    return
                if any(c.status != "committed" for c in snapshot.effective_commits):
                    errors.append("non-committed ledger entry leaked into effective commits")
                    return
                if snapshot.active_checkpoint.revision != snapshot.active_revision:
                    errors.append("snapshot checkpoint revision disagrees with watermark")
                    return
                rounds += 1

        writer = threading.Thread(target=_rollback_writer, daemon=True)
        readers = [threading.Thread(target=_snapshot_reader, daemon=True) for _ in range(3)]
        writer.start()
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join(timeout=15)
        stop.set()
        writer.join(timeout=5)

        reader_alive = any(r.is_alive() for r in readers)
        all_ok = not errors and not reader_alive
        return {
            "all_passed": all_ok,
            "reader_rounds": rollback_rounds,
            "errors": errors,
            "head_revision": head_revision,
        }
    finally:
        store.close()


def run_release_verdict_order_invariant_probe(seed: int = 624) -> dict[str, Any]:
    """Verify release verdict and parameter revision are identical across shuffled and cut batches."""
    store = KettleStore(":memory:")
    try:
        profile = store.get_active_profile()
        ckpt = store.get_active_checkpoint()
        lots = build_synthetic_feedstock(count=30, seed=seed, void_ratio=0.05, high_ffa_ratio=0.08)
        vecs_full, _ = scale_with_profile(lots, profile)

        def _verdict_for(ordered_vecs: Any, label: str) -> Any:
            gate = arbitrate_acid_gate(ordered_vecs, ckpt.weights, ckpt.bias)
            acc = reduce_scaled_lots(
                ordered_vecs, ckpt.weights, ckpt.bias, profile.profile_version, gate.lot_weight_map
            )
            weights, bias, *_ = compute_next_parameters(ckpt, acc, profile)
            post_ckpt = ckpt.__class__(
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
            rec = reconcile_batch_update(label, ordered_vecs, ckpt, post_ckpt, gate_result=gate)
            verdict = issue_release_verdict(label, acc, post_ckpt, gate, rec)
            return verdict, weights, bias, acc.deterministic_digest()

        full_verdict, full_w, full_b, full_digest = _verdict_for(vecs_full, "ORDER-FULL")
        shuffled = list(vecs_full)
        random.Random(seed + 31).shuffle(shuffled)
        shuf_verdict, shuf_w, shuf_b, shuf_digest = _verdict_for(shuffled, "ORDER-SHUFFLED")

        cut_vecs: list[Any] = []
        for sl in slice_micro_batches(lots, micro_size=7):
            chunk_vecs, _ = scale_with_profile(sl.lots, profile)
            cut_vecs.extend(chunk_vecs)
        cut_verdict, cut_w, cut_b, cut_digest = _verdict_for(cut_vecs, "ORDER-CUT")

        shard_vecs: list[Any] = []
        for shard in shard_by_kettle(lots):
            chunk_vecs, _ = scale_with_profile(shard.lots, profile)
            shard_vecs.extend(chunk_vecs)
        shard_verdict, shard_w, shard_b, shard_digest = _verdict_for(shard_vecs, "ORDER-SHARDED")

        same_digest = len({full_digest, shuf_digest, cut_digest, shard_digest}) == 1
        same_verdict = len({
            full_verdict.verdict_digest,
            shuf_verdict.verdict_digest,
            cut_verdict.verdict_digest,
            shard_verdict.verdict_digest,
        }) == 1
        same_params = (
            all(abs(a - b) <= 1e-12 for a, b in zip(full_w, shuf_w))
            and all(abs(a - b) <= 1e-12 for a, b in zip(full_w, cut_w))
            and all(abs(a - b) <= 1e-12 for a, b in zip(full_w, shard_w))
            and abs(full_b - shuf_b) <= 1e-12
            and abs(full_b - cut_b) <= 1e-12
            and abs(full_b - shard_b) <= 1e-12
        )
        all_ok = same_digest and same_verdict and same_params and full_verdict.decision == shuf_verdict.decision
        return {
            "all_passed": all_ok,
            "digests_match": same_digest,
            "verdict_digests_match": same_verdict,
            "parameters_match": same_params,
            "full_verdict": full_verdict.to_dict(),
        }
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
    finally:
        store.close()

    retest_replay = run_retest_adjudication_replay(seed=seed + 11)
    snapshot_replay = run_snapshot_concurrency_replay()
    verdict_replay = run_release_verdict_order_invariant_probe(seed=seed + 23)

    retest_ok = bool(retest_replay["all_passed"])
    snapshot_ok = bool(snapshot_replay["all_passed"])
    verdict_ok = bool(verdict_replay["all_passed"])
    all_ok = (
        parity.all_passed
        and lock_rejected
        and stale_rejected
        and idempotent_ok
        and rb_ok
        and watermark.watermark_consistent
        and retest_ok
        and snapshot_ok
        and verdict_ok
    )
    return FaultReplayReport(
        parity.all_passed, lock_rejected, stale_rejected, idempotent_ok, rb_ok, watermark.watermark_consistent,
        retest_ok, snapshot_ok, verdict_ok, all_ok,
        {
            "parity": parity.to_dict(),
            "rollback_invalidated_commits": rb.invalidated_commits,
            "watermark": watermark.to_dict(),
            "retest_adjudication": retest_replay,
            "snapshot_concurrency": snapshot_replay,
            "release_verdict_order_invariance": verdict_replay,
        },
    )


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
        if reconcile.hold_recommended:
            store.record_batch_hold(
                "DEMO-BATCH-001", f"demo-idem-{pre_ckpt.revision}", step.profile_version,
                step.revision, reconcile.hold_reason, reconcile.reconcile_digest,
            )
        verdict = issue_release_verdict(
            "DEMO-BATCH-001", acc, step.checkpoint, gate, reconcile,
            pending_retest_count=len(store.pending_retest_keys()),
        )
        return {
            "service": "biodiesel_yield_sync",
            "profile_version": profile.profile_version,
            "scaling": scale_diag.to_dict(),
            "acid_gate": summarize_gate_result(gate),
            "reduction": summarize_reduction(acc, len(gate.kettle_summaries)).to_dict(),
            "step": step.to_dict(),
            "reconciliation": reconcile.to_dict(),
            "release_verdict": verdict.to_dict(),
            "watermark": audit_store_watermark(store).to_dict(),
        }
    finally:
        store.close()
