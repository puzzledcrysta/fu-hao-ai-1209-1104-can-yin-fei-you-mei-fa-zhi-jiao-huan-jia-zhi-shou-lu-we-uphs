"""Unit tests for CLI subcommands and standard-library ThreadingHTTPServer endpoints."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from biodiesel_yield_sync.cli import run_cli
from biodiesel_yield_sync.http_api import AppState, create_http_server, dispatch_request
from biodiesel_yield_sync.kettle_store.service import KettleStore
from biodiesel_yield_sync.lipid_batch.service import build_synthetic_feedstock


class TestCliAndHttpApi(unittest.TestCase):
    def test_dispatch_healthz_routes_and_profiles(self) -> None:
        store = KettleStore(":memory:")
        try:
            state = AppState(store=store)
            code_h, body_h = dispatch_request("GET", "/healthz", None, state)
            self.assertEqual(code_h, 200)
            self.assertEqual(body_h["status"], "ok")
            self.assertEqual(body_h["active_profile"], "ENZ-V1")

            code_r, body_r = dispatch_request("GET", "/routes", None, state)
            self.assertEqual(code_r, 200)
            paths = {r["path"] for r in body_r["routes"]}
            self.assertIn("/api/ester/lots", paths)
            self.assertIn("/api/ester/rollback", paths)

            code_p, body_p = dispatch_request("GET", "/api/ester/profiles", None, state)
            self.assertEqual(code_p, 200)
            self.assertEqual(body_p["active_profile"]["profile_version"], "ENZ-V1")
        finally:
            store.close()

    def test_dispatch_post_lots_rollback_and_reconcile_flow(self) -> None:
        store = KettleStore(":memory:")
        try:
            state = AppState(store=store)
            lots = [lot.to_dict() for lot in build_synthetic_feedstock(count=20, seed=808, void_ratio=0.1)]
            status1, body1 = dispatch_request(
                "POST",
                "/api/ester/lots",
                {"batch_id": "API-B1", "idempotency_key": "api-k1", "expected_revision": 0, "lots": lots},
                state,
            )
            self.assertEqual(status1, 200)
            self.assertEqual(body1["revision"], 1)
            self.assertFalse(body1["idempotent_replay"])

            # Stale expected_revision triggers 409 Conflict
            status_conflict, _ = dispatch_request(
                "POST",
                "/api/ester/lots",
                {"batch_id": "API-B2", "idempotency_key": "api-k2", "expected_revision": 0, "lots": lots},
                state,
            )
            self.assertEqual(status_conflict, 409)

            status_rb, body_rb = dispatch_request(
                "POST",
                "/api/ester/rollback",
                {"target_revision": 0, "reason": "api_test_revert"},
                state,
            )
            self.assertEqual(status_rb, 200)
            self.assertEqual(body_rb["rolled_back_to"], 0)
            self.assertEqual(body_rb["invalidated_commits"], 1)

            status_rec, body_rec = dispatch_request("GET", "/api/ester/reconcile", None, state)
            self.assertEqual(status_rec, 200)
            self.assertTrue(body_rec["watermark_ok"])
            self.assertEqual(body_rec["active_revision"], 0)
        finally:
            store.close()

    def test_dispatch_error_codes_for_invalid_inputs_and_404(self) -> None:
        store = KettleStore(":memory:")
        try:
            state = AppState(store=store)
            code_bad, _ = dispatch_request("POST", "/api/ester/lots", {"lots": []}, state)
            self.assertEqual(code_bad, 400)
            code_nf, _ = dispatch_request("GET", "/api/ester/unknown", None, state)
            self.assertEqual(code_nf, 404)
            code_rb_nf, _ = dispatch_request("POST", "/api/ester/rollback", {"target_revision": 77}, state)
            self.assertEqual(code_rb_nf, 404)
        finally:
            store.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        store = KettleStore(":memory:")
        server, _ = create_http_server(host="127.0.0.1", port=0, store=store)
        port = server.server_address[1]
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)
            store.close()

    def test_cli_demo_and_bench_commands(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = run_cli(["demo", "--seed", "1104"])
        self.assertEqual(rc_demo, 0)
        demo_data = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_data["service"], "biodiesel_yield_sync")

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = run_cli(["bench", "--items", "30", "--batches", "5", "--seed", "304"])
        self.assertEqual(rc_bench, 0)
        bench_data = json.loads(buf_bench.getvalue())
        self.assertTrue(bench_data["bounded_memory_ok"])

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["fault-replay", "--seed", "204"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_passed"])


if __name__ == "__main__":
    unittest.main()
