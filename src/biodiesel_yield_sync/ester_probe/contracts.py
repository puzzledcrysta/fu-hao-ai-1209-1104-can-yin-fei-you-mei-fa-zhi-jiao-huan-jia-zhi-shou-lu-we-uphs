"""Contracts for multi-mode equivalence probes, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FiveWayParityReport:
    """Comparison across single-sample, micro-batch, full-batch, shuffled, and sharded modes."""

    profile_version: str
    sample_count: int
    active_lot_count: int
    void_masked_count: int
    max_grad_diff: float
    max_bias_diff: float
    max_weight_diff: float
    digests_match: bool
    all_passed: bool
    mode_digests: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification outcome for concurrency, version-switch, idempotency, and rollback replays."""

    parity_passed: bool
    optimistic_lock_rejected: bool
    stale_profile_rejected: bool
    idempotent_replay_verified: bool
    rollback_isolated_verified: bool
    watermark_consistent: bool
    retest_adjudication_verified: bool
    snapshot_concurrency_verified: bool
    release_verdict_order_invariant: bool
    all_passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchReport:
    """Latency, throughput, and tracemalloc bounded-memory benchmark output."""

    items: int
    batches: int
    active_lots_processed: int
    total_elapsed_ms: float
    p50_batch_ms: float
    p95_batch_ms: float
    throughput_lots_per_sec: float
    peak_memory_kib: float
    memory_per_item_bytes: float
    bounded_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batches": self.batches,
            "active_lots_processed": self.active_lots_processed,
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "p50_batch_ms": round(self.p50_batch_ms, 3),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "throughput_lots_per_sec": round(self.throughput_lots_per_sec, 2),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "memory_per_item_bytes": round(self.memory_per_item_bytes, 2),
            "bounded_memory_ok": self.bounded_memory_ok,
        }
