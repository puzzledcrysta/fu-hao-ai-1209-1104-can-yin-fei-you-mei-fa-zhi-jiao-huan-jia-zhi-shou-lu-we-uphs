"""Contracts for pending retest tickets, gradient exclusion masks, and reuse adjudication."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from biodiesel_yield_sync.kettle_store.contracts import RetestTicket


class RetestDeskError(ValueError):
    """Raised when retest registration or adjudication violates pending-lot invariants."""


@dataclass(frozen=True)
class RetestAdjudication:
    """Verdict on whether a previously registered retest result still applies to the live model."""

    ticket: RetestTicket
    decision: str  # reusable / rework_required
    basis_code: str
    basis_detail: str
    active_profile_version: str
    active_revision: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ticket"] = self.ticket.to_dict()
        return data
