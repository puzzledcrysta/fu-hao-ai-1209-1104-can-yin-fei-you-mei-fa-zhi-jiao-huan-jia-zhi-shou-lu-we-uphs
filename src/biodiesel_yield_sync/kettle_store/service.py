"""SQLite WAL persistence for enzyme profiles, FAME checkpoints, and rollback isolation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from typing import Sequence

from biodiesel_yield_sync.kettle_store.contracts import (
    CommitRecord,
    EnzymeProfile,
    FameCheckpoint,
    IsolatedLotRecord,
    KettleStoreError,
    OptimisticLockConflictError,
    ProfileVersionMismatchError,
    RevisionNotFoundError,
    RollbackOutcome,
)

DEFAULT_FEATURE_CENTERS: tuple[float, ...] = (4.2, 4.5, 3.2, 800.0, 42.0, 380.0)
DEFAULT_FEATURE_SCALES: tuple[float, ...] = (2.5, 1.2, 1.1, 450.0, 4.0, 90.0)
DEFAULT_INITIAL_WEIGHTS: tuple[float, ...] = (-1.15, 1.10, 1.45, -0.75, -0.35, 0.55)
DEFAULT_INITIAL_BIAS: float = 86.0

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS enzyme_profiles (
    profile_version TEXT PRIMARY KEY, enzyme_lot_code TEXT NOT NULL,
    feature_centers_json TEXT NOT NULL, feature_scales_json TEXT NOT NULL,
    activity_decay REAL NOT NULL, is_active INTEGER NOT NULL, created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS fame_checkpoints (
    revision INTEGER PRIMARY KEY, profile_version TEXT NOT NULL,
    weights_json TEXT NOT NULL, bias REAL NOT NULL, total_lots INTEGER NOT NULL,
    total_volume_l REAL NOT NULL, step_count INTEGER NOT NULL, digest TEXT NOT NULL,
    is_active INTEGER NOT NULL, created_at INTEGER NOT NULL,
    FOREIGN KEY (profile_version) REFERENCES enzyme_profiles(profile_version)
);
CREATE TABLE IF NOT EXISTS kettle_commit_history (
    idempotency_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL, profile_version TEXT NOT NULL,
    base_revision INTEGER NOT NULL, new_revision INTEGER NOT NULL, lot_count INTEGER NOT NULL,
    accepted_volume_l REAL NOT NULL, grad_norm REAL NOT NULL, status TEXT NOT NULL,
    committed_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS isolated_lots (
    isolation_id TEXT PRIMARY KEY, kettle_id TEXT NOT NULL, feed_lot TEXT NOT NULL,
    profile_version TEXT NOT NULL, reason_code TEXT NOT NULL, ffa_pct REAL NOT NULL,
    water_ppm REAL NOT NULL, created_at INTEGER NOT NULL
);
"""


def _checkpoint_digest(profile_version: str, weights: Sequence[float], bias: float, step_count: int) -> str:
    body = f"{profile_version}|{step_count}|{bias:.12f}|" + ",".join(f"{w:.12f}" for w in weights)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:24]


class KettleStore:
    """Thread-safe SQLite WAL repository enforcing optimistic locks and idempotent commits."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.executescript(_SCHEMA_SQL)
        self.bootstrap_default_profile()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def bootstrap_default_profile(self) -> None:
        with self._lock:
            cnt = self._conn.execute("SELECT COUNT(*) FROM enzyme_profiles").fetchone()[0]
            if cnt > 0:
                return
            now = int(time.time())
            digest = _checkpoint_digest("ENZ-V1", DEFAULT_INITIAL_WEIGHTS, DEFAULT_INITIAL_BIAS, 0)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO enzyme_profiles VALUES (?, ?, ?, ?, ?, 1, ?)",
                    ("ENZ-V1", "LIPASE-435-LOTA", json.dumps(list(DEFAULT_FEATURE_CENTERS)),
                     json.dumps(list(DEFAULT_FEATURE_SCALES)), 0.015, now),
                )
                self._conn.execute(
                    "INSERT INTO fame_checkpoints VALUES (0, ?, ?, ?, 0, 0.0, 0, ?, 1, ?)",
                    ("ENZ-V1", json.dumps(list(DEFAULT_INITIAL_WEIGHTS)), DEFAULT_INITIAL_BIAS, digest, now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_profile(r: sqlite3.Row) -> EnzymeProfile:
        return EnzymeProfile(
            str(r["profile_version"]), str(r["enzyme_lot_code"]),
            tuple(float(v) for v in json.loads(r["feature_centers_json"])),
            tuple(float(v) for v in json.loads(r["feature_scales_json"])),
            float(r["activity_decay"]), bool(r["is_active"]), int(r["created_at"]),
        )

    @staticmethod
    def _row_to_checkpoint(r: sqlite3.Row) -> FameCheckpoint:
        return FameCheckpoint(
            int(r["revision"]), str(r["profile_version"]),
            tuple(float(v) for v in json.loads(r["weights_json"])),
            float(r["bias"]), int(r["total_lots"]), float(r["total_volume_l"]),
            int(r["step_count"]), str(r["digest"]), bool(r["is_active"]), int(r["created_at"]),
        )

    def get_active_profile(self) -> EnzymeProfile:
        with self._lock:
            row = self._conn.execute("SELECT * FROM enzyme_profiles WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise KettleStoreError("No active enzyme profile found")
            return self._row_to_profile(row)

    def list_profiles(self) -> tuple[EnzymeProfile, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM enzyme_profiles ORDER BY created_at ASC, profile_version ASC"
            ).fetchall()
            return tuple(self._row_to_profile(r) for r in rows)

    def get_active_checkpoint(self) -> FameCheckpoint:
        with self._lock:
            row = self._conn.execute("SELECT * FROM fame_checkpoints WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise KettleStoreError("No active FAME checkpoint found")
            return self._row_to_checkpoint(row)

    def get_checkpoint(self, revision: int) -> FameCheckpoint:
        with self._lock:
            row = self._conn.execute("SELECT * FROM fame_checkpoints WHERE revision = ?", (revision,)).fetchone()
            if row is None:
                raise RevisionNotFoundError(f"Checkpoint revision {revision} not found")
            return self._row_to_checkpoint(row)

    def register_profile(
        self,
        profile_version: str,
        enzyme_lot_code: str,
        feature_centers: Sequence[float],
        feature_scales: Sequence[float],
        activity_decay: float = 0.015,
        activate: bool = True,
        initial_weights: Sequence[float] | None = None,
        initial_bias: float = DEFAULT_INITIAL_BIAS,
    ) -> tuple[EnzymeProfile, FameCheckpoint | None]:
        """Register a new enzyme recipe version and optionally activate a clean baseline checkpoint."""
        if len(feature_centers) != 6 or len(feature_scales) != 6 or any(s <= 0.0 for s in feature_scales):
            raise KettleStoreError("feature_centers and positive feature_scales must each have 6 values")
        now = int(time.time())
        weights = [float(w) for w in (initial_weights or DEFAULT_INITIAL_WEIGHTS)]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if activate:
                    self._conn.execute("UPDATE enzyme_profiles SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "INSERT INTO enzyme_profiles VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (profile_version, enzyme_lot_code, json.dumps([float(v) for v in feature_centers]),
                     json.dumps([float(v) for v in feature_scales]), float(activity_decay), int(activate), now),
                )
                ckpt: FameCheckpoint | None = None
                if activate:
                    next_rev = int(self._conn.execute("SELECT COALESCE(MAX(revision), -1) FROM fame_checkpoints").fetchone()[0]) + 1
                    self._conn.execute("UPDATE fame_checkpoints SET is_active = 0 WHERE is_active = 1")
                    digest = _checkpoint_digest(profile_version, weights, initial_bias, 0)
                    self._conn.execute(
                        "INSERT INTO fame_checkpoints VALUES (?, ?, ?, ?, 0, 0.0, 0, ?, 1, ?)",
                        (next_rev, profile_version, json.dumps(weights), float(initial_bias), digest, now),
                    )
                    ckpt = self._row_to_checkpoint(
                        self._conn.execute("SELECT * FROM fame_checkpoints WHERE revision = ?", (next_rev,)).fetchone()
                    )
                prof_row = self._conn.execute(
                    "SELECT * FROM enzyme_profiles WHERE profile_version = ?", (profile_version,)
                ).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_profile(prof_row), ckpt
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def commit_checkpoint(
        self,
        idempotency_key: str,
        batch_id: str,
        profile_version: str,
        expected_revision: int,
        new_weights: Sequence[float],
        new_bias: float,
        lot_count: int,
        accepted_volume_l: float,
        grad_norm: float,
        isolated_entries: Sequence[IsolatedLotRecord] = (),
    ) -> tuple[FameCheckpoint, bool]:
        """Atomically persist a new checkpoint with idempotency dedup and optimistic locking."""
        if not idempotency_key.strip():
            raise KettleStoreError("idempotency_key must be non-empty")
        now = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM kettle_commit_history WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if existing is not None and str(existing["status"]) == "committed":
                    saved = self._conn.execute(
                        "SELECT * FROM fame_checkpoints WHERE revision = ?", (int(existing["new_revision"]),)
                    ).fetchone()
                    self._conn.execute("COMMIT")
                    return self._row_to_checkpoint(saved), True

                active_prof = self._conn.execute("SELECT profile_version FROM enzyme_profiles WHERE is_active = 1 LIMIT 1").fetchone()
                if active_prof is None or str(active_prof["profile_version"]) != profile_version:
                    raise ProfileVersionMismatchError(f"Stale profile_version '{profile_version}'")

                active_row = self._conn.execute("SELECT * FROM fame_checkpoints WHERE is_active = 1 LIMIT 1").fetchone()
                if active_row is None:
                    raise KettleStoreError("No active checkpoint available")
                active_ckpt = self._row_to_checkpoint(active_row)
                if active_ckpt.revision != expected_revision:
                    raise OptimisticLockConflictError(
                        f"Expected revision {expected_revision}, active revision is {active_ckpt.revision}"
                    )

                next_rev = int(self._conn.execute("SELECT COALESCE(MAX(revision), -1) FROM fame_checkpoints").fetchone()[0]) + 1
                weights_list = [float(w) for w in new_weights]
                next_step = active_ckpt.step_count + 1
                digest = _checkpoint_digest(profile_version, weights_list, float(new_bias), next_step)
                self._conn.execute("UPDATE fame_checkpoints SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "INSERT INTO fame_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                    (next_rev, profile_version, json.dumps(weights_list), float(new_bias),
                     active_ckpt.total_lots + int(lot_count), active_ckpt.total_volume_l + float(accepted_volume_l),
                     next_step, digest, now),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO kettle_commit_history VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'committed', ?)",
                    (idempotency_key, batch_id, profile_version, expected_revision, next_rev,
                     int(lot_count), float(accepted_volume_l), float(grad_norm), now),
                )
                for rec in isolated_entries:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO isolated_lots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (rec.isolation_id, rec.kettle_id, rec.feed_lot, rec.profile_version,
                         rec.reason_code, rec.ffa_pct, rec.water_ppm, rec.created_at),
                    )
                saved_row = self._conn.execute("SELECT * FROM fame_checkpoints WHERE revision = ?", (next_rev,)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_checkpoint(saved_row), False
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_revision(self, target_revision: int, reason: str = "operator_rollback") -> RollbackOutcome:
        """Roll back active checkpoint and enzyme profile, quarantining all superseded commits."""
        now = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target_row = self._conn.execute("SELECT * FROM fame_checkpoints WHERE revision = ?", (target_revision,)).fetchone()
                if target_row is None:
                    raise RevisionNotFoundError(f"Revision {target_revision} does not exist")
                target_ckpt = self._row_to_checkpoint(target_row)
                cur_row = self._conn.execute("SELECT revision FROM fame_checkpoints WHERE is_active = 1 LIMIT 1").fetchone()
                prev_rev = int(cur_row["revision"]) if cur_row else target_revision

                stale = self._conn.execute(
                    "SELECT idempotency_key, batch_id, profile_version, new_revision FROM kettle_commit_history "
                    "WHERE new_revision > ? AND status = 'committed'", (target_revision,)
                ).fetchall()
                self._conn.execute(
                    "UPDATE kettle_commit_history SET status = 'rolled_back' WHERE new_revision > ? AND status = 'committed'",
                    (target_revision,),
                )
                for row in stale:
                    iso_id = f"RB-{target_revision}-{row['new_revision']}-{row['idempotency_key']}"[:64]
                    self._conn.execute(
                        "INSERT OR IGNORE INTO isolated_lots VALUES (?, 'ROLLBACK-QUARANTINE', ?, ?, ?, 0.0, 0.0, ?)",
                        (iso_id, str(row["batch_id"]), str(row["profile_version"]), f"rollback:{reason}", now),
                    )
                self._conn.execute("UPDATE fame_checkpoints SET is_active = 0 WHERE is_active = 1")
                self._conn.execute("UPDATE fame_checkpoints SET is_active = 1 WHERE revision = ?", (target_revision,))
                self._conn.execute("UPDATE enzyme_profiles SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "UPDATE enzyme_profiles SET is_active = 1 WHERE profile_version = ?", (target_ckpt.profile_version,)
                )
                refreshed = self._conn.execute("SELECT * FROM fame_checkpoints WHERE revision = ?", (target_revision,)).fetchone()
                self._conn.execute("COMMIT")
                return RollbackOutcome(target_revision, prev_rev, len(stale), len(stale), self._row_to_checkpoint(refreshed))
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_commits(self, limit: int = 50, include_rolled_back: bool = True) -> tuple[CommitRecord, ...]:
        sql = (
            "SELECT * FROM kettle_commit_history ORDER BY new_revision DESC LIMIT ?"
            if include_rolled_back
            else "SELECT * FROM kettle_commit_history WHERE status = 'committed' ORDER BY new_revision DESC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, (limit,)).fetchall()
            return tuple(
                CommitRecord(
                    str(r["idempotency_key"]), str(r["batch_id"]), str(r["profile_version"]),
                    int(r["base_revision"]), int(r["new_revision"]), int(r["lot_count"]),
                    float(r["accepted_volume_l"]), float(r["grad_norm"]), str(r["status"]), int(r["committed_at"]),
                )
                for r in rows
            )

    def list_isolated_lots(self, limit: int = 100) -> tuple[IsolatedLotRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM isolated_lots ORDER BY created_at DESC, isolation_id ASC LIMIT ?", (limit,)
            ).fetchall()
            return tuple(
                IsolatedLotRecord(
                    str(r["isolation_id"]), str(r["kettle_id"]), str(r["feed_lot"]), str(r["profile_version"]),
                    str(r["reason_code"]), float(r["ffa_pct"]), float(r["water_ppm"]), int(r["created_at"]),
                )
                for r in rows
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
