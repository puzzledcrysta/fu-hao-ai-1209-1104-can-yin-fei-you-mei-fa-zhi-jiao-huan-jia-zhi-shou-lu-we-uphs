"""Public facade for high-FFA and hydrolysis outlier kettle gating."""

from biodiesel_yield_sync.acid_gate.contracts import (
    AcidGateError,
    AcidGatePolicy,
    GateArbitrationResult,
    KettleGateSummary,
    LotGateDecision,
)
from biodiesel_yield_sync.acid_gate.service import (
    arbitrate_acid_gate,
    compute_tail_attenuation,
    summarize_gate_result,
)

__all__ = [
    "AcidGateError",
    "AcidGatePolicy",
    "GateArbitrationResult",
    "KettleGateSummary",
    "LotGateDecision",
    "arbitrate_acid_gate",
    "compute_tail_attenuation",
    "summarize_gate_result",
]
