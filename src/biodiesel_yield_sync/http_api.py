"""Standard-library ThreadingHTTPServer API for biodiesel FAME yield micro-batch sync."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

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
from biodiesel_yield_sync.yield_check.contracts import BatchReconciliation
from biodiesel_yield_sync.yield_check.service import audit_store_watermark, reconcile_batch_update

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness, active profile, and WAL journal check"},
    {"method": "GET", "path": "/routes", "summary": "List available biodiesel yield sync HTTP endpoints"},
    {"method": "POST", "path": "/api/ester/lots", "summary": "Submit feedstock micro-batch for gated gradient step"},
    {"method": "GET", "path": "/api/ester/profiles", "summary": "Inspect active/historical enzyme profiles and checkpoint"},
    {"method": "POST", "path": "/api/ester/rollback", "summary": "Roll back checkpoint revision and quarantine newer commits"},
    {"method": "GET", "path": "/api/ester/reconcile", "summary": "Fetch yield reconciliation summary and watermark audit"},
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

    gate = arbitrate_acid_gate(scaled_vecs, pre_ckpt.weights, pre_ckpt.bias)
    acc = reduce_scaled_lots(
        scaled_vecs,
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
        vectors=scaled_vecs,
        pre_checkpoint=pre_ckpt,
        post_checkpoint=step.checkpoint,
        gate_result=gate,
    )
    state.last_reconciliation = reconcile
    reduction = summarize_reduction(acc, shard_count=len(gate.kettle_summaries))

    return HTTPStatus.OK, {
        "batch_id": batch_id,
        "revision": step.revision,
        "profile_version": step.profile_version,
        "idempotent_replay": step.idempotent_replay,
        "accepted_lots": gate.accepted_count,
        "downweighted_lots": gate.downweighted_count,
        "isolated_lots": gate.isolated_count,
        "reduction": reduction.to_dict(),
        "step": step.to_dict(),
        "reconciliation": reconcile.to_dict(),
    }


def _handle_post_rollback(payload: dict[str, Any], state: AppState) -> tuple[int, dict[str, Any]]:
    if "target_revision" not in payload:
        return HTTPStatus.BAD_REQUEST, {"error": "target_revision is required"}
    target_rev = int(payload["target_revision"])
    reason = str(payload.get("reason") or "api_rollback").strip()
    outcome = state.store.rollback_to_revision(target_rev, reason=reason)
    watermark = audit_store_watermark(state.store)
    return HTTPStatus.OK, {
        "rolled_back_to": outcome.target_revision,
        "previous_revision": outcome.previous_revision,
        "invalidated_commits": outcome.invalidated_commits,
        "quarantined_count": outcome.quarantined_count,
        "active_checkpoint": outcome.active_checkpoint.to_dict(),
        "watermark": watermark.to_dict(),
    }


def dispatch_request(
    method: str,
    raw_path: str,
    body: dict[str, Any] | None,
    state: AppState,
) -> tuple[int, dict[str, Any]]:
    """Pure in-process HTTP route dispatcher used by both the server and fast unit tests."""
    verb = method.upper()
    path = urlparse(raw_path).path.rstrip("/") or "/"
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
            watermark = audit_store_watermark(state.store)
            commits = state.store.list_commits(limit=20, include_rolled_back=True)
            isolated = state.store.list_isolated_lots(limit=50)
            return HTTPStatus.OK, {
                "active_revision": watermark.active_revision,
                "active_profile": watermark.active_profile_version,
                "watermark_ok": watermark.watermark_consistent,
                "watermark": watermark.to_dict(),
                "last_reconciliation": (
                    state.last_reconciliation.to_dict() if state.last_reconciliation is not None else None
                ),
                "isolated_count": len(isolated),
                "recent_commits": [c.to_dict() for c in commits],
            }

        if verb == "POST" and path == "/api/ester/lots":
            return _handle_post_lots(payload, state)

        if verb == "POST" and path == "/api/ester/rollback":
            return _handle_post_rollback(payload, state)

        return HTTPStatus.NOT_FOUND, {"error": f"No route registered for {verb} {path}"}
    except (OptimisticLockConflictError, ProfileVersionMismatchError) as exc:
        return HTTPStatus.CONFLICT, {"error": str(exc)}
    except RevisionNotFoundError as exc:
        return HTTPStatus.NOT_FOUND, {"error": str(exc)}
    except (LipidBatchError, EnzymeScaleError, ReactorSumError, EsterStepError, ValueError) as exc:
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
