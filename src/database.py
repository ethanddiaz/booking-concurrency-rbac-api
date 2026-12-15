"""Thread-safe SQLite persistence layer with BEGIN IMMEDIATE transactions and optimistic locking."""

from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "booking_system.db"


class DatabaseManager:
    """Manages SQLite schema initialization and serialized atomic transactions."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        env_path = os.environ.get("DATABASE_PATH")
        resolved = Path(db_path) if db_path is not None else (Path(env_path) if env_path else DEFAULT_DB_PATH)
        self.db_path = resolved.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured for WAL concurrency and manual transactions."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        return conn

    @contextmanager
    def transaction(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """Acquire the application RLock and run an explicit SQLite transaction."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;" if immediate else "BEGIN;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Provide a consistent read connection protected by the manager RLock."""
        with self._lock:
            conn = self._connect()
            try:
                yield conn
            finally:
                conn.close()

    def init_schema(self) -> None:
        """Create tables, constraints, and telemetry counters if they do not exist."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        email TEXT NOT NULL UNIQUE,
                        full_name TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL CHECK (role IN ('ADMIN', 'STAFF', 'CLIENT')),
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS services (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        description TEXT NOT NULL,
                        duration_minutes INTEGER NOT NULL CHECK (duration_minutes > 0),
                        price REAL NOT NULL CHECK (price >= 0),
                        active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS time_slots (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        service_id INTEGER NOT NULL REFERENCES services(id) ON DELETE CASCADE,
                        staff_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                        start_time TEXT NOT NULL,
                        end_time TEXT NOT NULL,
                        capacity INTEGER NOT NULL CHECK (capacity > 0),
                        booked_count INTEGER NOT NULL DEFAULT 0
                            CHECK (booked_count >= 0 AND booked_count <= capacity),
                        version INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS bookings (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        slot_id INTEGER NOT NULL REFERENCES time_slots(id) ON DELETE CASCADE,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        status TEXT NOT NULL CHECK (
                            status IN ('PENDING', 'CONFIRMED', 'COMPLETED', 'CANCELLED')
                        ),
                        notes TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        actor_email TEXT NOT NULL,
                        role TEXT NOT NULL,
                        action TEXT NOT NULL,
                        booking_id INTEGER,
                        previous_state TEXT,
                        new_state TEXT,
                        detail TEXT,
                        timestamp TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS telemetry_counters (
                        key TEXT PRIMARY KEY,
                        value INTEGER NOT NULL DEFAULT 0
                    );

                    INSERT OR IGNORE INTO telemetry_counters (key, value)
                    VALUES ('blocked_conflicts_409', 0);

                    CREATE INDEX IF NOT EXISTS idx_slots_service ON time_slots(service_id);
                    CREATE INDEX IF NOT EXISTS idx_bookings_user ON bookings(user_id);
                    CREATE INDEX IF NOT EXISTS idx_bookings_slot ON bookings(slot_id);
                    CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_logs(id DESC);
                    """
                )
            finally:
                conn.close()

    def increment_counter(self, key: str, amount: int = 1) -> int:
        """Atomically increment a named telemetry counter and return the updated value."""
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO telemetry_counters (key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = value + excluded.value
                """,
                (key, amount),
            )
            row = conn.execute(
                "SELECT value FROM telemetry_counters WHERE key = ?",
                (key,),
            ).fetchone()
            return int(row["value"]) if row else amount
