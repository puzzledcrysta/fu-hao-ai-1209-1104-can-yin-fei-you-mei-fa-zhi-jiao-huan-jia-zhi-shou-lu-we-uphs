"""Pending retest registration, gradient exclusion masks, and version-aware reuse adjudication."""

from __future__ import annotations

from typing import Iterable, Sequence

from biodiesel_yield_sync.enzyme_scale.contracts import ScaledFeedstockVector
from biodiesel_yield_sync.kettle_store.contracts import RetestTicket
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.retest_desk.contracts import RetestAdjudication, RetestDeskError

# A retest result remains valid only while the live recipe and the revision lineage are unchanged.
_BASIS_SAME_LINEAGE = "same_profile_and_revision_lineage"
_BASIS_PROFILE_SWITCHED = "active_profile_switched"
_BASIS_ROLLED_BACK = "revision_lineage_rolled_back"
_BASIS_ADVANCED = "new_revision_committed_after_registration"


def register_pending_retest(
    store: KettleStore,
    kettle_id: str,
    feed_lot: str,
    batch_ts: int,
    reason_code: str,
) -> RetestTicket:
    """Open (or return the existing) pending retest ticket for one quarantined lot."""
    if not kettle_id.strip() or not feed_lot.strip():
        raise RetestDeskError("kettle_id and feed_lot must be non-empty")
    profile = store.get_active_profile()
    revision = store.get_active_checkpoint().revision
    return store.register_retest_ticket(
        kettle_id=kettle_id,
        feed_lot=feed_lot,
        batch_ts=int(batch_ts),
        profile_version=profile.profile_version,
        registered_revision=revision,
        reason_code=reason_code,
    )


def mask_pending_retest_vectors(
    vectors: Sequence[ScaledFeedstockVector],
    store: KettleStore,
) -> tuple[tuple[ScaledFeedstockVector, ...], tuple[ScaledFeedstockVector, ...]]:
    """Split scaled vectors into (eligible, pending_retest) without blocking sibling kettles."""
    pending_keys = store.pending_retest_keys()
    if not pending_keys:
        return tuple(vectors), ()
    eligible: list[ScaledFeedstockVector] = []
    excluded: list[ScaledFeedstockVector] = []
    for vec in vectors:
        if vec.canonical_key() in pending_keys:
            excluded.append(vec)
        else:
            eligible.append(vec)
    return tuple(eligible), tuple(excluded)


def _adjudicate_ticket(ticket: RetestTicket, store: KettleStore) -> RetestAdjudication:
    active_profile = store.get_active_profile()
    active_ckpt = store.get_active_checkpoint()
    snapshot = store.reconcile_snapshot()
    effective_revisions = {c.new_revision for c in snapshot.effective_commits}
    # Revision 0 is the bootstrap baseline checkpoint and never appears in the commit ledger;
    # any lineage anchored on it remains valid until the watermark drops below it.
    baseline_revision = min((c.base_revision for c in snapshot.effective_commits), default=active_ckpt.revision)
    lineage_alive = effective_revisions | {baseline_revision}

    if ticket.profile_version != active_profile.profile_version:
        decision, basis = "rework_required", _BASIS_PROFILE_SWITCHED
        detail = (
            f"ticket pinned to {ticket.profile_version} but active profile is "
            f"{active_profile.profile_version}; stale retest signals cannot enter the new model"
        )
    elif ticket.registered_revision > active_ckpt.revision:
        decision, basis = "rework_required", _BASIS_ROLLED_BACK
        detail = (
            f"registered revision {ticket.registered_revision} is above the live watermark "
            f"{active_ckpt.revision}; the lineage it was measured against was rolled back"
        )
    elif ticket.registered_revision == active_ckpt.revision:
        decision, basis = "reusable", _BASIS_SAME_LINEAGE
        detail = (
            f"active revision {active_ckpt.revision} and profile {active_profile.profile_version} "
            f"are unchanged since registration; the retest result still describes the live model"
        )
    elif ticket.registered_revision not in lineage_alive:
        decision, basis = "rework_required", _BASIS_ROLLED_BACK
        detail = (
            f"registered revision {ticket.registered_revision} is absent from the effective ledger "
            f"at watermark {active_ckpt.revision}; it was withdrawn by rollback"
        )
    else:
        decision, basis = "reusable", _BASIS_ADVANCED
        detail = (
            f"new batches advanced revision {ticket.registered_revision} -> {active_ckpt.revision} "
            f"under the same profile {active_profile.profile_version} and an unbroken committed lineage; "
            f"the retest result remains applicable"
        )

    return RetestAdjudication(
        ticket=ticket,
        decision=decision,
        basis_code=basis,
        basis_detail=detail,
        active_profile_version=active_profile.profile_version,
        active_revision=active_ckpt.revision,
    )


def adjudicate_retest(store: KettleStore, ticket_id: str) -> RetestAdjudication:
    """Decide whether a registered retest result survives profile switches, rollbacks, and new batches."""
    ticket = store.get_retest_ticket(ticket_id)
    if ticket is None:
        raise RetestDeskError(f"Retest ticket {ticket_id} does not exist")
    verdict = _adjudicate_ticket(ticket, store)
    store.adjudicate_retest_ticket(
        ticket_id=ticket_id,
        new_status=verdict.decision,
        verdict_basis=verdict.basis_code,
        adjudicated_revision=verdict.active_revision,
    )
    return verdict


def adjudicate_all_pending(store: KettleStore) -> tuple[RetestAdjudication, ...]:
    """Re-evaluate every open retest ticket against the current effective version in one sweep."""
    verdicts: list[RetestAdjudication] = []
    for ticket in store.list_retest_tickets(status="pending", limit=10000):
        verdicts.append(adjudicate_retest(store, ticket.ticket_id))
    return tuple(verdicts)


def pending_retest_keys(store: KettleStore) -> frozenset[tuple[str, str, int]]:
    """Convenience accessor for callers that only need the gradient exclusion key set."""
    return store.pending_retest_keys()


def summarize_pending(tickets: Iterable[RetestTicket]) -> list[dict[str, object]]:
    """Serialize retest tickets for compact HTTP/CLI telemetry."""
    return [ticket.to_dict() for ticket in tickets]
