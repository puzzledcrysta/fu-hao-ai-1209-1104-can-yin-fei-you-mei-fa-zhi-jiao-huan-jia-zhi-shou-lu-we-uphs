"""Public facade for pending retest registration, gradient masks, and reuse adjudication."""

from biodiesel_yield_sync.retest_desk.contracts import RetestAdjudication, RetestDeskError
from biodiesel_yield_sync.retest_desk.service import (
    adjudicate_all_pending,
    adjudicate_retest,
    mask_pending_retest_vectors,
    pending_retest_keys,
    register_pending_retest,
    summarize_pending,
)

__all__ = [
    "RetestAdjudication",
    "RetestDeskError",
    "adjudicate_all_pending",
    "adjudicate_retest",
    "mask_pending_retest_vectors",
    "pending_retest_keys",
    "register_pending_retest",
    "summarize_pending",
]
