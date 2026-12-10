"""Public facade for micro-batch gradient clipping, decay scheduling, and step commits."""

from biodiesel_yield_sync.ester_step.contracts import (
    EsterStepError,
    StepConfig,
    StepOutcome,
)
from biodiesel_yield_sync.ester_step.service import (
    apply_accumulated_step,
    clip_gradient_vector,
    compute_decayed_lr,
    compute_next_parameters,
)

__all__ = [
    "EsterStepError",
    "StepConfig",
    "StepOutcome",
    "apply_accumulated_step",
    "clip_gradient_vector",
    "compute_decayed_lr",
    "compute_next_parameters",
]
