"""Command-line interface for biodiesel FAME yield micro-batch sync and diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from biodiesel_yield_sync.ester_probe.service import (
    run_bounded_memory_bench,
    run_end_to_end_demo,
    run_fault_replay_suite,
)
from biodiesel_yield_sync.http_api import create_http_server
from biodiesel_yield_sync.kettle_store.service import KettleStore


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="biodiesel_yield_sync",
        description="Enzymatic transesterification FAME biodiesel yield micro-batch sync CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("demo", help="Run end-to-end FAME yield sync demonstration")
    demo_parser.add_argument("--db", default=":memory:", help="SQLite DB path (default: :memory:)")
    demo_parser.add_argument("--seed", type=int, default=1104, help="Deterministic feedstock seed")

    bench_parser = subparsers.add_parser("bench", help="Measure latency, throughput, and tracemalloc memory")
    bench_parser.add_argument("--items", type=int, default=600, help="Total feedstock lot count")
    bench_parser.add_argument("--batches", type=int, default=30, help="Number of sequential micro-batches")
    bench_parser.add_argument("--seed", type=int, default=304, help="Deterministic feedstock seed")

    fault_parser = subparsers.add_parser(
        "fault-replay",
        help="Replay five-way numeric parity, lock conflicts, profile switches, and rollbacks",
    )
    fault_parser.add_argument("--seed", type=int, default=204, help="Deterministic fault replay seed")

    serve_parser = subparsers.add_parser("serve", help="Start standard-library ThreadingHTTPServer API")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("BIODIESEL_PORT", "18483")),
        help="Bind TCP port (default: 18483)",
    )
    serve_parser.add_argument(
        "--db",
        default=os.environ.get("BIODIESEL_DB_PATH", ":memory:"),
        help="SQLite WAL file path or :memory:",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Dispatch parsed CLI arguments and emit structured JSON telemetry."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        result = run_end_to_end_demo(db_path=args.db, seed=args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        report = run_bounded_memory_bench(items=args.items, batches=args.batches, seed=args.seed)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.bounded_memory_ok else 1

    if args.command == "fault-replay":
        report = run_fault_replay_suite(seed=args.seed)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command == "serve":
        store = KettleStore(args.db)
        server, _ = create_http_server(host=args.host, port=args.port, store=store)
        actual_port = server.server_address[1]
        print(
            json.dumps(
                {
                    "status": "listening",
                    "host": args.host,
                    "port": actual_port,
                    "journal_mode": store.journal_mode(),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            store.close()
        return 0

    parser.print_help()
    return 2


def main() -> None:
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
