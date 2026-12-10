"""Pre/post FAME yield reconciliation digest generation and watermark consistency audits."""

from __future__ import annotations

import hashlib
import math
from typing import Mapping, Sequence

from biodiesel_yield_sync.acid_gate.contracts import GateArbitrationResult
from biodiesel_yield_sync.enzyme_scale.contracts import ScaledFeedstockVector
from biodiesel_yield_sync.kettle_store.contracts import FameCheckpoint
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.reactor_sum.service import predict_fame_yield
from biodiesel_yield_sync.yield_check.contracts import (
    BatchReconciliation,
    ReconcilePolicy,
    WatermarkAudit,
    YieldCheckError,
)


def evaluate_yield_metrics(
    vectors: Sequence[ScaledFeedstockVector],
    weights: Sequence[float],
    bias: float,
    lot_weights: Mapping[tuple[str, str, int], float] | None = None,
) -> tuple[float, float, float, int]:
    """Compute volume-weighted MAE, RMSE, and max absolute residual on active lots."""
    ordered = sorted(vectors, key=lambda item: item.canonical_key())
    abs_terms: list[float] = []
    sq_terms: list[float] = []
    vol_terms: list[float] = []
    max_abs_err = 0.0
    evaluated = 0

    for vec in ordered:
        factor = 1.0 if lot_weights is None else float(lot_weights.get(vec.canonical_key(), 1.0))
        if not math.isfinite(factor) or factor <= 0.0:
            continue
        eff_vol = vec.lot_volume_l * factor
        if not math.isfinite(eff_vol) or eff_vol <= 0.0:
            continue
        pred = predict_fame_yield(vec.scaled_features, weights, bias)
        err = abs(pred - vec.fame_yield_pct)
        abs_terms.append(eff_vol * err)
        sq_terms.append(eff_vol * err * err)
        vol_terms.append(eff_vol)
        if err > max_abs_err:
            max_abs_err = err
        evaluated += 1

    total_vol = math.fsum(vol_terms)
    if evaluated == 0 or total_vol <= 0.0:
        return 0.0, 0.0, 0.0, 0

    mae = math.fsum(abs_terms) / total_vol
    rmse = math.sqrt(math.fsum(sq_terms) / total_vol)
    return mae, rmse, max_abs_err, evaluated


def _build_reconcile_digest(
    batch_id: str,
    profile_version: str,
    pre_ckpt: FameCheckpoint,
    post_ckpt: FameCheckpoint,
    evaluated_lots: int,
    pre_rmse: float,
    post_rmse: float,
) -> str:
    body = (
        f"{batch_id}|{profile_version}|{pre_ckpt.revision}->{post_ckpt.revision}|"
        f"{pre_ckpt.digest}|{post_ckpt.digest}|{evaluated_lots}|"
        f"{pre_rmse:.8f}|{post_rmse:.8f}"
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:24]


def reconcile_batch_update(
    batch_id: str,
    vectors: Sequence[ScaledFeedstockVector],
    pre_checkpoint: FameCheckpoint,
    post_checkpoint: FameCheckpoint,
    gate_result: GateArbitrationResult | None = None,
    policy: ReconcilePolicy | None = None,
) -> BatchReconciliation:
    """Reconcile FAME yield residuals before and after a micro-batch parameter commit."""
    active_policy = policy or ReconcilePolicy()
    active_policy.validate()

    if pre_checkpoint.profile_version != post_checkpoint.profile_version:
        raise YieldCheckError(
            f"Cannot reconcile across different enzyme profiles: "
            f"'{pre_checkpoint.profile_version}' vs '{post_checkpoint.profile_version}'"
        )
    profile_version = post_checkpoint.profile_version
    for vec in vectors:
        if vec.profile_version != profile_version:
            raise YieldCheckError(
                f"Vector lot {vec.feed_lot} belongs to '{vec.profile_version}', expected '{profile_version}'"
            )

    lot_weights = gate_result.lot_weight_map if gate_result is not None else None
    isolated_count = gate_result.isolated_count if gate_result is not None else 0

    pre_mae, pre_rmse, _, evaluated = evaluate_yield_metrics(
        vectors, pre_checkpoint.weights, pre_checkpoint.bias, lot_weights=lot_weights
    )
    post_mae, post_rmse, post_max_err, _ = evaluate_yield_metrics(
        vectors, post_checkpoint.weights, post_checkpoint.bias, lot_weights=lot_weights
    )
    rmse_delta = post_rmse - pre_rmse

    hold_reasons: list[str] = []
    if evaluated == 0:
        hold_reasons.append("zero_evaluated_active_lots")
    if rmse_delta > active_policy.max_rmse_regression_pct:
        hold_reasons.append(f"rmse_regression_exceeded({rmse_delta:.3f})")
    if post_max_err > active_policy.max_abs_drift_pct and rmse_delta > 0.0:
        hold_reasons.append(f"post_update_max_drift({post_max_err:.3f})")
    if gate_result is not None:
        total_seen = gate_result.accepted_count + gate_result.downweighted_count + gate_result.isolated_count
        iso_ratio = (gate_result.isolated_count / total_seen) if total_seen > 0 else 1.0
        if gate_result.requires_batch_hold or iso_ratio > active_policy.max_isolated_ratio:
            hold_reasons.append(f"acid_gate_isolation_ratio({iso_ratio:.2f})")

    digest = _build_reconcile_digest(
        batch_id=batch_id,
        profile_version=profile_version,
        pre_ckpt=pre_checkpoint,
        post_ckpt=post_checkpoint,
        evaluated_lots=evaluated,
        pre_rmse=pre_rmse,
        post_rmse=post_rmse,
    )
    return BatchReconciliation(
        batch_id=batch_id,
        profile_version=profile_version,
        pre_revision=pre_checkpoint.revision,
        post_revision=post_checkpoint.revision,
        evaluated_lots=evaluated,
        pre_mae=pre_mae,
        post_mae=post_mae,
        pre_rmse=pre_rmse,
        post_rmse=post_rmse,
        rmse_delta=rmse_delta,
        max_abs_residual=post_max_err,
        isolated_count=isolated_count,
        hold_recommended=bool(hold_reasons),
        hold_reason="; ".join(hold_reasons) if hold_reasons else "aligned",
        reconcile_digest=digest,
    )


def audit_store_watermark(store: KettleStore) -> WatermarkAudit:
    """Verify active checkpoint, enzyme profile, commit ledger, and rollback isolation align."""
    active_profile = store.get_active_profile()
    active_ckpt = store.get_active_checkpoint()
    all_commits = store.list_commits(limit=10000, include_rolled_back=True)
    isolated = store.list_isolated_lots(limit=10000)

    notes: list[str] = []
    consistent = True

    if active_ckpt.profile_version != active_profile.profile_version:
        consistent = False
        notes.append(
            f"profile mismatch: checkpoint uses {active_ckpt.profile_version}, "
            f"active profile is {active_profile.profile_version}"
        )

    stray_future_commits = [
        c for c in all_commits if c.status == "committed" and c.new_revision > active_ckpt.revision
    ]
    if stray_future_commits:
        consistent = False
        notes.append(f"{len(stray_future_commits)} committed batches exceed active revision {active_ckpt.revision}")

    active_profile_committed = [
        c
        for c in all_commits
        if c.status == "committed"
        and c.profile_version == active_ckpt.profile_version
        and c.new_revision <= active_ckpt.revision
    ]
    ledger_lots = sum(c.lot_count for c in active_profile_committed)
    rolled_back_cnt = sum(1 for c in all_commits if c.status == "rolled_back")

    if ledger_lots != active_ckpt.total_lots:
        consistent = False
        notes.append(
            f"lot watermark mismatch: checkpoint total_lots={active_ckpt.total_lots} vs ledger={ledger_lots}"
        )

    if not notes:
        notes.append("watermark_aligned")

    return WatermarkAudit(
        active_revision=active_ckpt.revision,
        active_profile_version=active_profile.profile_version,
        checkpoint_total_lots=active_ckpt.total_lots,
        ledger_committed_lots=ledger_lots,
        rolled_back_commits=rolled_back_cnt,
        isolated_lot_count=len(isolated),
        watermark_consistent=consistent,
        audit_notes=tuple(notes),
    )
