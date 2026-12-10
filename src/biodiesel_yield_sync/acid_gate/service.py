"""High-FFA waste cooking oil tail preservation and outlier kettle quarantine arbitration."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Sequence

from biodiesel_yield_sync.acid_gate.contracts import (
    AcidGatePolicy,
    GateArbitrationResult,
    KettleGateSummary,
    LotGateDecision,
)
from biodiesel_yield_sync.enzyme_scale.contracts import ScaledFeedstockVector
from biodiesel_yield_sync.kettle_store.contracts import IsolatedLotRecord
from biodiesel_yield_sync.reactor_sum.service import predict_fame_yield


def compute_tail_attenuation(
    ffa_pct: float,
    water_ppm: float,
    abs_residual: float,
    policy: AcidGatePolicy,
) -> tuple[str, float, str]:
    """Classify a feedstock lot as accept, smooth down-weight, or hard isolate."""
    if ffa_pct > policy.hard_ffa_pct:
        return "isolate", 0.0, "hard_ffa_saponification_risk"
    if water_ppm > policy.hard_water_ppm:
        return "isolate", 0.0, "hard_water_hydrolysis_risk"
    if abs_residual > policy.max_residual_pct:
        return "isolate", 0.0, "extreme_yield_residual_outlier"

    weight = 1.0
    reasons: list[str] = []

    if ffa_pct > policy.soft_ffa_pct:
        span = policy.hard_ffa_pct - policy.soft_ffa_pct
        ratio = min(1.0, (ffa_pct - policy.soft_ffa_pct) / span)
        ffa_weight = 1.0 - ratio * (1.0 - policy.min_tail_weight)
        weight = min(weight, ffa_weight)
        reasons.append("tail_high_ffa_attenuated")

    if water_ppm > policy.soft_water_ppm:
        span = policy.hard_water_ppm - policy.soft_water_ppm
        ratio = min(1.0, (water_ppm - policy.soft_water_ppm) / span)
        water_weight = 1.0 - ratio * (1.0 - policy.min_tail_weight)
        weight = min(weight, water_weight)
        reasons.append("tail_elevated_water_attenuated")

    if reasons:
        return "downweight", round(max(policy.min_tail_weight, weight), 6), "+".join(reasons)
    return "accept", 1.0, "within_envelope"


def _make_isolation_id(profile_version: str, kettle_id: str, feed_lot: str, reason_code: str) -> str:
    raw = f"{profile_version}|{kettle_id}|{feed_lot}|{reason_code}"
    return "ISO-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def arbitrate_acid_gate(
    vectors: Sequence[ScaledFeedstockVector],
    weights: Sequence[float],
    bias: float,
    policy: AcidGatePolicy | None = None,
    now_ts: int | None = None,
) -> GateArbitrationResult:
    """Evaluate lot-level tail attenuation and kettle-level quorum quarantine."""
    active_policy = policy or AcidGatePolicy()
    active_policy.validate()
    stamp = int(time.time()) if now_ts is None else int(now_ts)

    if not vectors:
        return GateArbitrationResult(
            profile_version="NONE",
            decisions=(),
            lot_weight_map={},
            kettle_summaries=(),
            isolated_records=(),
            accepted_count=0,
            downweighted_count=0,
            isolated_count=0,
            requires_batch_hold=True,
        )

    profile_version = vectors[0].profile_version
    ordered = sorted(vectors, key=lambda item: item.canonical_key())

    preliminary: list[LotGateDecision] = []
    by_kettle: dict[str, list[LotGateDecision]] = {}

    for vec in ordered:
        pred = predict_fame_yield(vec.scaled_features, weights, bias)
        abs_res = abs(pred - vec.fame_yield_pct)
        action, factor, reason = compute_tail_attenuation(
            ffa_pct=vec.raw_ffa_pct,
            water_ppm=vec.raw_water_ppm,
            abs_residual=abs_res,
            policy=active_policy,
        )
        decision = LotGateDecision(
            canonical_key=vec.canonical_key(),
            kettle_id=vec.kettle_id,
            feed_lot=vec.feed_lot,
            action=action,
            weight_factor=factor,
            reason_code=reason,
            ffa_pct=vec.raw_ffa_pct,
            water_ppm=vec.raw_water_ppm,
            abs_residual=abs_res,
        )
        preliminary.append(decision)
        by_kettle.setdefault(vec.kettle_id, []).append(decision)

    quarantined_kettles: set[str] = set()
    for kettle_id, items in by_kettle.items():
        if len(items) >= active_policy.min_kettle_quorum_lots:
            iso_cnt = sum(1 for item in items if item.action == "isolate")
            if (iso_cnt / len(items)) >= active_policy.kettle_quorum_isolate_ratio:
                quarantined_kettles.add(kettle_id)

    final_decisions: list[LotGateDecision] = []
    weight_map: dict[tuple[str, str, int], float] = {}
    isolated_records: list[IsolatedLotRecord] = []
    accepted_count = 0
    downweighted_count = 0
    isolated_count = 0

    for item in preliminary:
        if item.kettle_id in quarantined_kettles and item.action != "isolate":
            upgraded = LotGateDecision(
                canonical_key=item.canonical_key,
                kettle_id=item.kettle_id,
                feed_lot=item.feed_lot,
                action="isolate",
                weight_factor=0.0,
                reason_code="kettle_acid_quorum_quarantine",
                ffa_pct=item.ffa_pct,
                water_ppm=item.water_ppm,
                abs_residual=item.abs_residual,
            )
            final_decisions.append(upgraded)
        else:
            final_decisions.append(item)

    kettle_buckets: dict[str, list[LotGateDecision]] = {}
    for dec in final_decisions:
        weight_map[dec.canonical_key] = dec.weight_factor
        kettle_buckets.setdefault(dec.kettle_id, []).append(dec)
        if dec.action == "accept":
            accepted_count += 1
        elif dec.action == "downweight":
            downweighted_count += 1
        else:
            isolated_count += 1
            isolated_records.append(
                IsolatedLotRecord(
                    isolation_id=_make_isolation_id(
                        profile_version,
                        dec.kettle_id,
                        dec.feed_lot,
                        dec.reason_code,
                    ),
                    kettle_id=dec.kettle_id,
                    feed_lot=dec.feed_lot,
                    profile_version=profile_version,
                    reason_code=dec.reason_code,
                    ffa_pct=dec.ffa_pct,
                    water_ppm=dec.water_ppm,
                    created_at=stamp,
                )
            )

    kettle_summaries: list[KettleGateSummary] = []
    for kettle_id in sorted(kettle_buckets):
        items = kettle_buckets[kettle_id]
        kettle_summaries.append(
            KettleGateSummary(
                kettle_id=kettle_id,
                total_lots=len(items),
                accepted_count=sum(1 for i in items if i.action == "accept"),
                downweighted_count=sum(1 for i in items if i.action == "downweight"),
                isolated_count=sum(1 for i in items if i.action == "isolate"),
                kettle_quarantined=kettle_id in quarantined_kettles,
            )
        )

    total = len(final_decisions)
    requires_hold = (accepted_count + downweighted_count == 0) or (isolated_count / total >= 0.5)
    return GateArbitrationResult(
        profile_version=profile_version,
        decisions=tuple(final_decisions),
        lot_weight_map=weight_map,
        kettle_summaries=tuple(kettle_summaries),
        isolated_records=tuple(isolated_records),
        accepted_count=accepted_count,
        downweighted_count=downweighted_count,
        isolated_count=isolated_count,
        requires_batch_hold=requires_hold,
    )


def summarize_gate_result(result: GateArbitrationResult) -> dict[str, Any]:
    """Serialize GateArbitrationResult into concise operational telemetry."""
    return {
        "profile_version": result.profile_version,
        "accepted_count": result.accepted_count,
        "downweighted_count": result.downweighted_count,
        "isolated_count": result.isolated_count,
        "requires_batch_hold": result.requires_batch_hold,
        "kettles": [ks.to_dict() for ks in result.kettle_summaries],
        "isolated_lots": [rec.to_dict() for rec in result.isolated_records],
    }
