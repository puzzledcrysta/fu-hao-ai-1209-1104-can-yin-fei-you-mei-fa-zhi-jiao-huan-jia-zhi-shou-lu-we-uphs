"""Public facade for five-way parity fuzzing, fault replay, and bounded-memory benchmarks."""

from biodiesel_yield_sync.ester_probe.contracts import (
    BenchReport,
    FaultReplayReport,
    FiveWayParityReport,
)
from biodiesel_yield_sync.ester_probe.service import (
    run_bounded_memory_bench,
    run_end_to_end_demo,
    run_fault_replay_suite,
    run_five_way_parity_probe,
    run_release_verdict_order_invariant_probe,
    run_retest_adjudication_replay,
    run_snapshot_concurrency_replay,
)

__all__ = [
    "BenchReport",
    "FaultReplayReport",
    "FiveWayParityReport",
    "run_bounded_memory_bench",
    "run_end_to_end_demo",
    "run_fault_replay_suite",
    "run_five_way_parity_probe",
    "run_release_verdict_order_invariant_probe",
    "run_retest_adjudication_replay",
    "run_snapshot_concurrency_replay",
]
