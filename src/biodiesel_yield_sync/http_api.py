"""Standard-library ThreadingHTTPServer API for biodiesel FAME yield micro-batch sync."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from biodiesel_yield_sync.acid_gate.service import arbitrate_acid_gate, summarize_gate_result
from biodiesel_yield_sync.enzyme_scale.contracts import EnzymeScaleError
from biodiesel_yield_sync.enzyme_scale.service import scale_with_profile
from biodiesel_yield_sync.ester_step.contracts import EsterStepError, StepConfig
from biodiesel_yield_sync.ester_step.service import apply_accumulated_step
from biodiesel_yield_sync.kettle_store.contracts import (
    KettleStoreError,
    OptimisticLockConflictError,
    ProfileVersionMismatchError,
    RevisionNotFoundError,
)
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.contracts import LipidBatchError
from biodiesel_yield_sync.lipid_batch.service import filter_window_and_mask, parse_feedstock_lots
from biodiesel_yield_sync.reactor_sum.contracts import ReactorSumError
from biodiesel_yield_sync.reactor_sum.service import reduce_scaled_lots, summarize_reduction
from biodiesel_yield_sync.retest_desk.contracts import RetestDeskError
from biodiesel_yield_sync.retest_desk.service import (
    adjudicate_retest,
    mask_pending_retest_vectors,
    register_pending_retest,
)
from biodiesel_yield_sync.yield_check.contracts import BatchReconciliation
from biodiesel_yield_sync.yield_check.service import (
    audit_snapshot_watermark,
    issue_release_verdict,
    reconcile_batch_update,
)

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness, active profile, and WAL journal check"},
    {"method": "GET", "path": "/routes", "summary": "List available biodiesel yield sync HTTP endpoints"},
    {"method": "POST", "path": "/api/ester/lots", "summary": "Submit feedstock micro-batch for gated gradient step"},
    {"method": "GET", "path": "/api/ester/profiles", "summary": "Inspect active/historical enzyme profiles and checkpoint"},
    {"method": "POST", "path": "/api/ester/rollback", "summary": "Roll back checkpoint revision and quarantine newer commits"},
    {"method": "GET", "path": "/api/ester/reconcile", "summary": "Fetch effective-version reconciliation snapshot and watermark audit"},
    {"method": "POST", "path": "/api/ester/retest/register", "summary": "Open a pending retest ticket that is excluded from online gradients"},
    {"method": "GET", "path": "/api/ester/retest", "summary": "List retest tickets, optionally filtered by status"},
    {"method": "POST", "path": "/api/ester/retest/adjudicate", "summary": "Decide whether a retest result survives new batches, switches, or rollbacks"},
)


@dataclass
class AppState:
    """Shared runtime state injected into request dispatchers and HTTP handler instances."""

    store: KettleStore
    step_config: StepConfig = field(default_factory=StepConfig)
    last_reconciliation: BatchReconciliation | None = None


def _handle_post_lots(payload: dict[str, Any], state: AppState) -> tuple[int, dict[str, Any]]:
    raw_lots = payload.get("lots")
    if not isinstance(raw_lots, list) or not raw_lots:
        return HTTPStatus.BAD_REQUEST, {"error": "lots must be a non-empty JSON list"}

    batch_id = str(payload.get("batch_id") or "API-BATCH").strip()
    idempotency_key = str(payload.get("idempotency_key") or "").strip()
    if not idempotency_key:
        return HTTPStatus.BAD_REQUEST, {"error": "idempotency_key is required"}

    cutoff_raw = payload.get("cutoff_ts")
    cutoff_ts = int(cutoff_raw) if cutoff_raw is not None else None
    water_offset = float(payload.get("water_baseline_offset", 0.0))

    parsed = parse_feedstock_lots(raw_lots)
    windowed, win_summary = filter_window_and_mask(parsed, cutoff_ts=cutoff_ts)
    active_profile = state.store.get_active_profile()
    pre_ckpt = state.store.get_active_checkpoint()
    expected_rev = (
        int(payload["expected_revision"])
        if payload.get("expected_revision") is not None
        else pre_ckpt.revision
    )

    scaled_vecs, scale_diag = scale_with_profile(
        windowed, active_profile, water_baseline_offset=water_offset
    )
    if not scaled_vecs:
        return HTTPStatus.BAD_REQUEST, {
            "error": "No valid non-void feedstock lots remained after masking and sentinel filtering",
            "window_summary": {
                "total_received": win_summary.total_received,
                "void_masked_count": win_summary.void_masked_count,
                "future_trimmed_count": win_summary.future_trimmed_count,
            },
            "scaling": scale_diag.to_dict(),
        }

    # Lots awaiting retest are held out of the online model but never block sibling kettles.
    eligible_vecs, retest_excluded = mask_pending_retest_vectors(scaled_vecs, state.store)
    pending_retest_count = len(retest_excluded)
    if not eligible_vecs:
        return HTTPStatus.UNPROCESSABLE_ENTITY, {
            "error": "Every valid lot in this batch is pending retest; no gradient contribution is allowed",
            "pending_retest_lots": [v.canonical_key() for v in retest_excluded],
        }

    gate = arbitrate_acid_gate(eligible_vecs, pre_ckpt.weights, pre_ckpt.bias)
    acc = reduce_scaled_lots(
        eligible_vecs,
        pre_ckpt.weights,
        pre_ckpt.bias,
        profile_version=active_profile.profile_version,
        lot_weights=gate.lot_weight_map,
    )
    if acc.active_lot_count == 0:
        return HTTPStatus.UNPROCESSABLE_ENTITY, {
            "error": "All lots in batch were quarantined by acid_gate",
            "acid_gate": summarize_gate_result(gate),
        }

    step = apply_accumulated_step(
        store=state.store,
        accumulator=acc,
        batch_id=batch_id,
        idempotency_key=idempotency_key,
        expected_revision=expected_rev,
        config=state.step_config,
        gate_result=gate,
    )
    reconcile = reconcile_batch_update(
        batch_id=batch_id,
        vectors=eligible_vecs,
        pre_checkpoint=pre_ckpt,
        post_checkpoint=step.checkpoint,
        gate_result=gate,
    )
    # A high-acid hold is recorded even though the online checkpoint already advanced; profile
    # switches and rollbacks automatically supersede holds that no longer address the live model.
    hold_record = None
    if reconcile.hold_recommended and not step.idempotent_replay:
        hold_record = state.store.record_batch_hold(
            batch_id=batch_id,
            idempotency_key=idempotency_key,
            profile_version=step.profile_version,
            checkpoint_revision=step.revision,
            hold_reason=reconcile.hold_reason,
            reconcile_digest=reconcile.reconcile_digest,
        )
    state.last_reconciliation = reconcile
    verdict = issue_release_verdict(
        batch_id=batch_id,
        accumulator=acc,
        checkpoint=step.checkpoint,
        gate_result=gate,
        reconciliation=reconcile,
        pending_retest_count=pending_retest_count,
    )
    reduction = summarize_reduction(acc, shard_count=len(gate.kettle_summaries))

    return HTTPStatus.OK, {
        "batch_id": batch_id,
        "revision": step.revision,
        "profile_version": step.profile_version,
        "idempotent_replay": step.idempotent_replay,
        "accepted_lots": gate.accepted_count,
        "downweighted_lots": gate.downweighted_count,
        "isolated_lots": gate.isolated_count,
        "pending_retest_excluded": pending_retest_count,
        "reduction": reduction.to_dict(),
        "step": step.to_dict(),
        "reconciliation": reconcile.to_dict(),
        "batch_hold": hold_record.to_dict() if hold_record is not None else None,
        "release_verdict": verdict.to_dict(),
    }


def _handle_post_rollback(payload: dict[str, Any], state: AppState) -> tuple[int, dict[str, Any]]:
    if "target_revision" not in payload:
        return HTTPStatus.BAD_REQUEST, {"error": "target_revision is required"}
    target_rev = int(payload["target_revision"])
    reason = str(payload.get("reason") or "api_rollback").strip()
    outcome = state.store.rollback_to_revision(target_rev, reason=reason)
    snapshot = state.store.reconcile_snapshot()
    watermark = audit_snapshot_watermark(snapshot)
    return HTTPStatus.OK, {
        "rolled_back_to": outcome.target_revision,
        "previous_revision": outcome.previous_revision,
        "invalidated_commits": outcome.invalidated_commits,
        "quarantined_count": outcome.quarantined_count,
        "active_checkpoint": outcome.active_checkpoint.to_dict(),
        "watermark": watermark.to_dict(),
        "reopened_retest_tickets": [t.to_dict() for t in snapshot.pending_retest_tickets],
    }


def _handle_retest_register(payload: dict[str, Any], state: AppState) -> tuple[int, dict[str, Any]]:
    missing = [key for key in ("kettle_id", "feed_lot", "batch_ts") if payload.get(key) is None]
    if missing:
        return HTTPStatus.BAD_REQUEST, {"error": f"missing required fields: {', '.join(missing)}"}
    reason = str(payload.get("reason_code") or "manual_retest_request").strip()
    ticket = register_pending_retest(
        state.store,
        kettle_id=str(payload["kettle_id"]),
        feed_lot=str(payload["feed_lot"]),
        batch_ts=int(payload["batch_ts"]),
        reason_code=reason,
    )
    return HTTPStatus.OK, {"ticket": ticket.to_dict()}


def _handle_retest_adjudicate(payload: dict[str, Any], state: AppState) -> tuple[int, dict[str, Any]]:
    ticket_id = payload.get("ticket_id")
    if not ticket_id:
        return HTTPStatus.BAD_REQUEST, {"error": "ticket_id is required"}
    verdict = adjudicate_retest(state.store, str(ticket_id))
    return HTTPStatus.OK, {"adjudication": verdict.to_dict()}


def dispatch_request(
    method: str,
    raw_path: str,
    body: dict[str, Any] | None,
    state: AppState,
) -> tuple[int, dict[str, Any]]:
    """Pure in-process HTTP route dispatcher used by both the server and fast unit tests."""
    verb = method.upper()
    parsed_url = urlparse(raw_path)
    path = parsed_url.path.rstrip("/") or "/"
    query = {key: values[-1] for key, values in parse_qs(parsed_url.query).items()}
    payload = body if isinstance(body, dict) else {}

    try:
        if verb == "GET" and path == "/healthz":
            profile = state.store.get_active_profile()
            ckpt = state.store.get_active_checkpoint()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "biodiesel_yield_sync",
                "journal_mode": state.store.journal_mode(),
                "active_profile": profile.profile_version,
                "active_revision": ckpt.revision,
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {
                "service": "biodiesel_yield_sync",
                "routes": list(ROUTE_CATALOG),
            }

        if verb == "GET" and path == "/api/ester/profiles":
            return HTTPStatus.OK, {
                "active_profile": state.store.get_active_profile().to_dict(),
                "profiles": [p.to_dict() for p in state.store.list_profiles()],
                "active_checkpoint": state.store.get_active_checkpoint().to_dict(),
            }

        if verb == "GET" and path == "/api/ester/reconcile":
            # Single snapshot: every figure in this response describes the same effective version.
            snapshot = state.store.reconcile_snapshot()
            watermark = audit_snapshot_watermark(snapshot)
            include_rolled_back = query.get("include_rolled_back", "false").lower() in ("1", "true", "yes")
            include_holds = query.get("include_holds", "true").lower() in ("1", "true", "yes")
            response: dict[str, Any] = {
                "active_revision": snapshot.active_revision,
                "active_profile": snapshot.active_profile_version,
                "watermark_ok": watermark.watermark_consistent,
                "watermark": watermark.to_dict(),
                "snapshot_captured_at": snapshot.captured_at,
                "last_reconciliation": (
                    state.last_reconciliation.to_dict() if state.last_reconciliation is not None else None
                ),
                "isolated_count": len(snapshot.isolated_lots),
                "effective_commits": [c.to_dict() for c in snapshot.effective_commits[-20:]],
                "pending_retest_tickets": [t.to_dict() for t in snapshot.pending_retest_tickets],
            }
            if include_holds:
                response["open_holds"] = [h.to_dict() for h in snapshot.open_holds]
                response["superseded_holds"] = [h.to_dict() for h in snapshot.superseded_holds]
            if include_rolled_back:
                response["rolled_back_commits"] = [c.to_dict() for c in snapshot.rolled_back_commits]
            return HTTPStatus.OK, response

        if verb == "POST" and path == "/api/ester/lots":
            return _handle_post_lots(payload, state)

        if verb == "POST" and path == "/api/ester/rollback":
            return _handle_post_rollback(payload, state)

        if verb == "POST" and path == "/api/ester/retest/register":
            return _handle_retest_register(payload, state)

        if verb == "GET" and path == "/api/ester/retest":
            status_filter = query.get("status")
            tickets = state.store.list_retest_tickets(status=status_filter, limit=100)
            return HTTPStatus.OK, {"tickets": [t.to_dict() for t in tickets]}

        if verb == "POST" and path == "/api/ester/retest/adjudicate":
            return _handle_retest_adjudicate(payload, state)

        return HTTPStatus.NOT_FOUND, {"error": f"No route registered for {verb} {path}"}
    except (OptimisticLockConflictError, ProfileVersionMismatchError) as exc:
        return HTTPStatus.CONFLICT, {"error": str(exc)}
    except RevisionNotFoundError as exc:
        return HTTPStatus.NOT_FOUND, {"error": str(exc)}
    except (LipidBatchError, EnzymeScaleError, ReactorSumError, EsterStepError, RetestDeskError, ValueError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
    except KettleStoreError as exc:
        return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18483,
    store: KettleStore | None = None,
) -> tuple[ThreadingHTTPServer, AppState]:
    """Instantiate a ThreadingHTTPServer bound to the given host/port and KettleStore."""
    app_state = AppState(store=store or KettleStore(":memory:"))

    class BiodieselAPIHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}, None
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return None, f"Invalid JSON request body: {exc}"
            if not isinstance(parsed, dict):
                return None, "JSON request body must be an object"
            return parsed, None

        def do_GET(self) -> None:  # noqa: N802
            status, payload = dispatch_request("GET", self.path, None, app_state)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err})
                return
            status, payload = dispatch_request("POST", self.path, body, app_state)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), BiodieselAPIHandler)
    return server, app_state
