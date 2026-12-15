"""Core domain services: auth, seeding, slot management, atomic booking, and audit telemetry."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from src.database import DatabaseManager
from src.security import (
    AuthenticatedUser,
    Role,
    create_access_token,
    hash_password,
    verify_password,
)
from src.state_machine import (
    BookingStatus,
    InvalidStateTransitionError,
    TransitionPermissionError,
    should_release_slot_capacity,
    validate_booking_transition,
)


class DomainError(Exception):
    """Base domain error mapped to an HTTP status code."""

    status_code: int = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnauthorizedError(DomainError):
    status_code = 401


class ForbiddenError(DomainError):
    status_code = 403


class NotFoundError(DomainError):
    status_code = 404


class ConflictError(DomainError):
    status_code = 409


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BookingService:
    """Encapsulates all business operations backed by thread-safe SQLite transactions."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def seed_demo_data(self) -> None:
        """Populate demo accounts, services, and 8 upcoming slots if the database is empty."""
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        now_iso = _utc_now_iso()

        with self.db.transaction(immediate=True) as conn:
            user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if user_count == 0:
                demo_users = [
                    ("admin@demo.com", "Elena Vance (Admin)", "Admin123!", Role.ADMIN.value),
                    ("staff@demo.com", "Marcus Thorne (Staff)", "Staff123!", Role.STAFF.value),
                    ("client@demo.com", "Aria Chen (Client)", "Client123!", Role.CLIENT.value),
                ]
                for email, full_name, pwd, role in demo_users:
                    conn.execute(
                        """
                        INSERT INTO users (email, full_name, password_hash, role, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (email, full_name, hash_password(pwd), role, now_iso),
                    )

            service_count = conn.execute("SELECT COUNT(*) FROM services").fetchone()[0]
            if service_count == 0:
                demo_services = [
                    (
                        "Executive Architecture Review",
                        "Deep-dive review of distributed systems, scaling bottlenecks, and fault tolerance.",
                        60,
                        250.0,
                    ),
                    (
                        "Cloud Security & RBAC Audit",
                        "Zero-trust API surface analysis, JWT hardening, and least-privilege role modeling.",
                        45,
                        180.0,
                    ),
                    (
                        "Database Concurrency Tuning",
                        "Lock contention diagnostics, optimistic CAS strategies, and transaction isolation tuning.",
                        30,
                        140.0,
                    ),
                ]
                for name, desc, duration, price in demo_services:
                    conn.execute(
                        """
                        INSERT INTO services (name, description, duration_minutes, price, active, created_at)
                        VALUES (?, ?, ?, ?, 1, ?)
                        """,
                        (name, desc, duration, price, now_iso),
                    )

            slot_count = conn.execute("SELECT COUNT(*) FROM time_slots").fetchone()[0]
            if slot_count == 0:
                staff_row = conn.execute(
                    "SELECT id FROM users WHERE role = 'STAFF' ORDER BY id LIMIT 1"
                ).fetchone()
                staff_id = int(staff_row["id"]) if staff_row else None
                service_rows = conn.execute("SELECT id, duration_minutes FROM services ORDER BY id").fetchall()

                # Seed 8 upcoming slots: first 4 with capacity=1 for double-booking collision demos,
                # followed by multi-capacity slots.
                slot_specs = [
                    (0, 2, 1),   # 1-cap collision demo slot #1
                    (1, 4, 1),   # 1-cap collision demo slot #2
                    (2, 6, 1),   # 1-cap collision demo slot #3
                    (0, 8, 1),   # 1-cap collision demo slot #4
                    (1, 24, 2),
                    (2, 26, 3),
                    (0, 28, 4),
                    (1, 30, 2),
                ]
                for svc_idx, offset_hours, capacity in slot_specs:
                    svc = service_rows[svc_idx % len(service_rows)]
                    start_dt = now + timedelta(hours=offset_hours)
                    end_dt = start_dt + timedelta(minutes=int(svc["duration_minutes"]))
                    conn.execute(
                        """
                        INSERT INTO time_slots (
                            service_id, staff_id, start_time, end_time,
                            capacity, booked_count, version, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, 0, 1, ?)
                        """,
                        (
                            int(svc["id"]),
                            staff_id,
                            start_dt.isoformat(timespec="seconds"),
                            end_dt.isoformat(timespec="seconds"),
                            capacity,
                            now_iso,
                        ),
                    )

                conn.execute(
                    """
                    INSERT INTO audit_logs (
                        actor_email, role, action, booking_id,
                        previous_state, new_state, detail, timestamp
                    )
                    VALUES (?, ?, ?, NULL, NULL, NULL, ?, ?)
                    """,
                    (
                        "system@bootstrap",
                        Role.ADMIN.value,
                        "SYSTEM_SEEDED",
                        "Initialized 3 demo RBAC accounts, 3 services, and 8 time slots.",
                        now_iso,
                    ),
                )

    def register_client(self, *, email: str, full_name: str, password: str) -> dict[str, Any]:
        """Register a new CLIENT account; raises 409 Conflict on duplicate email."""
        normalized_email = email.strip().lower()
        now_iso = _utc_now_iso()
        pwd_hash = hash_password(password)

        try:
            with self.db.transaction(immediate=True) as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO users (email, full_name, password_hash, role, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (normalized_email, full_name.strip(), pwd_hash, Role.CLIENT.value, now_iso),
                )
                user_id = int(cursor.lastrowid)
                conn.execute(
                    """
                    INSERT INTO audit_logs (
                        actor_email, role, action, booking_id,
                        previous_state, new_state, detail, timestamp
                    )
                    VALUES (?, ?, 'USER_REGISTERED', NULL, NULL, NULL, ?, ?)
                    """,
                    (
                        normalized_email,
                        Role.CLIENT.value,
                        f"Registered new CLIENT user id={user_id}",
                        now_iso,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"Email '{normalized_email}' is already registered") from exc

        return {
            "id": user_id,
            "email": normalized_email,
            "full_name": full_name.strip(),
            "role": Role.CLIENT.value,
            "created_at": now_iso,
        }

    def authenticate_user(self, *, email: str, password: str) -> dict[str, Any]:
        """Verify credentials and issue a signed JWT access token."""
        normalized_email = email.strip().lower()
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT id, email, full_name, password_hash, role FROM users WHERE email = ?",
                (normalized_email,),
            ).fetchone()

        if row is None or not verify_password(password, row["password_hash"]):
            raise UnauthorizedError("Invalid email or password")

        token = create_access_token(
            user_id=int(row["id"]),
            email=row["email"],
            full_name=row["full_name"],
            role=row["role"],
        )
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": int(row["id"]),
                "email": row["email"],
                "full_name": row["full_name"],
                "role": row["role"],
            },
        }

    def list_services(self) -> list[dict[str, Any]]:
        """Return all active bookable services."""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, name, description, duration_minutes, price, active, created_at
                FROM services
                ORDER BY id ASC
                """
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "name": r["name"],
                "description": r["description"],
                "duration_minutes": int(r["duration_minutes"]),
                "price": float(r["price"]),
                "active": bool(r["active"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def create_service(
        self,
        *,
        name: str,
        description: str,
        duration_minutes: int,
        price: float,
        actor: AuthenticatedUser,
    ) -> dict[str, Any]:
        """Create a new bookable service and record an audit log entry."""
        now_iso = _utc_now_iso()
        with self.db.transaction(immediate=True) as conn:
            cursor = conn.execute(
                """
                INSERT INTO services (name, description, duration_minutes, price, active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (name.strip(), description.strip(), duration_minutes, price, now_iso),
            )
            service_id = int(cursor.lastrowid)
            conn.execute(
                """
                INSERT INTO audit_logs (
                    actor_email, role, action, booking_id,
                    previous_state, new_state, detail, timestamp
                )
                VALUES (?, ?, 'SERVICE_CREATED', NULL, NULL, NULL, ?, ?)
                """,
                (actor.email, actor.role.value, f"Created service '{name.strip()}' (id={service_id})", now_iso),
            )
        return {
            "id": service_id,
            "name": name.strip(),
            "description": description.strip(),
            "duration_minutes": duration_minutes,
            "price": float(price),
            "active": True,
            "created_at": now_iso,
        }

    def list_slots(self) -> list[dict[str, Any]]:
        """List all time slots with capacity, booked_count, available_spots, version, and status."""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    ts.id,
                    ts.service_id,
                    s.name AS service_name,
                    ts.staff_id,
                    u.full_name AS staff_name,
                    ts.start_time,
                    ts.end_time,
                    ts.capacity,
                    ts.booked_count,
                    ts.version,
                    ts.created_at
                FROM time_slots ts
                JOIN services s ON s.id = ts.service_id
                LEFT JOIN users u ON u.id = ts.staff_id
                ORDER BY ts.start_time ASC, ts.id ASC
                """
            ).fetchall()

        results = []
        for r in rows:
            capacity = int(r["capacity"])
            booked = int(r["booked_count"])
            available = max(0, capacity - booked)
            results.append(
                {
                    "id": int(r["id"]),
                    "service_id": int(r["service_id"]),
                    "service_name": r["service_name"],
                    "staff_id": int(r["staff_id"]) if r["staff_id"] is not None else None,
                    "staff_name": r["staff_name"],
                    "start_time": r["start_time"],
                    "end_time": r["end_time"],
                    "capacity": capacity,
                    "booked_count": booked,
                    "available_spots": available,
                    "version": int(r["version"]),
                    "status": "OPEN" if available > 0 else "FULL",
                    "created_at": r["created_at"],
                }
            )
        return results

    def create_slot(
        self,
        *,
        service_id: int,
        start_time: datetime,
        capacity: int,
        staff_id: int | None,
        actor: AuthenticatedUser,
    ) -> dict[str, Any]:
        """Create a new time slot for an existing service."""
        now_iso = _utc_now_iso()
        with self.db.transaction(immediate=True) as conn:
            svc = conn.execute(
                "SELECT id, name, duration_minutes FROM services WHERE id = ?",
                (service_id,),
            ).fetchone()
            if svc is None:
                raise NotFoundError(f"Service id={service_id} not found")

            resolved_staff_id = staff_id
            if resolved_staff_id is None and actor.role == Role.STAFF:
                resolved_staff_id = actor.id
            if resolved_staff_id is not None:
                staff_row = conn.execute(
                    "SELECT id, full_name FROM users WHERE id = ? AND role IN ('ADMIN', 'STAFF')",
                    (resolved_staff_id,),
                ).fetchone()
                if staff_row is None:
                    raise NotFoundError(f"Staff user id={resolved_staff_id} not found")
                staff_name = staff_row["full_name"]
            else:
                staff_name = None

            start_utc = (
                start_time.astimezone(timezone.utc)
                if start_time.tzinfo
                else start_time.replace(tzinfo=timezone.utc)
            )
            end_utc = start_utc + timedelta(minutes=int(svc["duration_minutes"]))
            start_iso = start_utc.isoformat(timespec="seconds")
            end_iso = end_utc.isoformat(timespec="seconds")

            cursor = conn.execute(
                """
                INSERT INTO time_slots (
                    service_id, staff_id, start_time, end_time,
                    capacity, booked_count, version, created_at
                )
                VALUES (?, ?, ?, ?, ?, 0, 1, ?)
                """,
                (service_id, resolved_staff_id, start_iso, end_iso, capacity, now_iso),
            )
            slot_id = int(cursor.lastrowid)
            conn.execute(
                """
                INSERT INTO audit_logs (
                    actor_email, role, action, booking_id,
                    previous_state, new_state, detail, timestamp
                )
                VALUES (?, ?, 'SLOT_CREATED', NULL, NULL, 'OPEN', ?, ?)
                """,
                (
                    actor.email,
                    actor.role.value,
                    f"Created slot id={slot_id} for service '{svc['name']}' (capacity={capacity})",
                    now_iso,
                ),
            )

        return {
            "id": slot_id,
            "service_id": service_id,
            "service_name": svc["name"],
            "staff_id": resolved_staff_id,
            "staff_name": staff_name,
            "start_time": start_iso,
            "end_time": end_iso,
            "capacity": capacity,
            "booked_count": 0,
            "available_spots": capacity,
            "version": 1,
            "status": "OPEN",
            "created_at": now_iso,
        }

    def create_booking(
        self,
        *,
        slot_id: int,
        notes: str | None,
        actor: AuthenticatedUser,
    ) -> dict[str, Any]:
        """Atomically reserve a slot spot using RLock + BEGIN IMMEDIATE + optimistic version check.

        Raises NotFoundError (404) if slot doesn't exist.
        Raises ConflictError (409) if slot is full or concurrently modified.
        """
        now_iso = _utc_now_iso()
        conflict_detected = False

        with self.db.transaction(immediate=True) as conn:
            user_row = conn.execute("SELECT id FROM users WHERE id = ?", (actor.id,)).fetchone()
            if user_row is None:
                raise UnauthorizedError("Authenticated user account no longer exists")

            slot = conn.execute(
                """
                SELECT ts.id, ts.service_id, s.name AS service_name,
                       ts.start_time, ts.end_time, ts.capacity, ts.booked_count, ts.version
                FROM time_slots ts
                JOIN services s ON s.id = ts.service_id
                WHERE ts.id = ?
                """,
                (slot_id,),
            ).fetchone()
            if slot is None:
                raise NotFoundError(f"Time slot id={slot_id} not found")

            current_version = int(slot["version"])
            # Optimistic Compare-And-Swap inside serialized BEGIN IMMEDIATE transaction
            updated = conn.execute(
                """
                UPDATE time_slots
                SET booked_count = booked_count + 1,
                    version = version + 1
                WHERE id = ? AND version = ? AND booked_count < capacity
                """,
                (slot_id, current_version),
            )
            if updated.rowcount != 1:
                conflict_detected = True
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO bookings (slot_id, user_id, status, notes, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        slot_id,
                        actor.id,
                        BookingStatus.PENDING.value,
                        notes.strip() if notes else None,
                        now_iso,
                        now_iso,
                    ),
                )
                booking_id = int(cursor.lastrowid)
                conn.execute(
                    """
                    INSERT INTO audit_logs (
                        actor_email, role, action, booking_id,
                        previous_state, new_state, detail, timestamp
                    )
                    VALUES (?, ?, 'BOOKING_CREATED', ?, NULL, ?, ?, ?)
                    """,
                    (
                        actor.email,
                        actor.role.value,
                        booking_id,
                        BookingStatus.PENDING.value,
                        f"Reserved slot id={slot_id} (version {current_version} -> {current_version + 1})",
                        now_iso,
                    ),
                )
                return {
                    "id": booking_id,
                    "slot_id": slot_id,
                    "service_id": int(slot["service_id"]),
                    "service_name": slot["service_name"],
                    "start_time": slot["start_time"],
                    "end_time": slot["end_time"],
                    "user_id": actor.id,
                    "user_email": actor.email,
                    "user_name": actor.full_name,
                    "status": BookingStatus.PENDING.value,
                    "notes": notes.strip() if notes else None,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                }

        # Executed outside the booking transaction when CAS fails so the metric & audit entry persist
        if conflict_detected:
            self._record_conflict(slot_id=slot_id, actor=actor, now_iso=now_iso)
            raise ConflictError("Slot capacity exhausted or concurrent modification detected")

        raise ConflictError("Slot capacity exhausted or concurrent modification detected")

    def _record_conflict(self, *, slot_id: int, actor: AuthenticatedUser, now_iso: str) -> None:
        """Persist telemetry for blocked 409 concurrency collisions."""
        with self.db.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO telemetry_counters (key, value)
                VALUES ('blocked_conflicts_409', 1)
                ON CONFLICT(key) DO UPDATE SET value = value + 1
                """
            )
            conn.execute(
                """
                INSERT INTO audit_logs (
                    actor_email, role, action, booking_id,
                    previous_state, new_state, detail, timestamp
                )
                VALUES (?, ?, 'CONCURRENCY_CONFLICT_BLOCKED', NULL, NULL, '409_CONFLICT', ?, ?)
                """,
                (
                    actor.email,
                    actor.role.value,
                    f"Blocked double-booking attempt on slot id={slot_id}",
                    now_iso,
                ),
            )

    def list_bookings(self, *, actor: AuthenticatedUser) -> list[dict[str, Any]]:
        """Return all bookings for ADMIN/STAFF, or only personal bookings for CLIENT."""
        query = """
            SELECT
                b.id,
                b.slot_id,
                ts.service_id,
                s.name AS service_name,
                ts.start_time,
                ts.end_time,
                b.user_id,
                u.email AS user_email,
                u.full_name AS user_name,
                b.status,
                b.notes,
                b.created_at,
                b.updated_at
            FROM bookings b
            JOIN time_slots ts ON ts.id = b.slot_id
            JOIN services s ON s.id = ts.service_id
            JOIN users u ON u.id = b.user_id
        """
        params: tuple[Any, ...] = ()
        if actor.role == Role.CLIENT:
            query += " WHERE b.user_id = ?"
            params = (actor.id,)
        query += " ORDER BY b.id DESC"

        with self.db.read_connection() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "id": int(r["id"]),
                "slot_id": int(r["slot_id"]),
                "service_id": int(r["service_id"]),
                "service_name": r["service_name"],
                "start_time": r["start_time"],
                "end_time": r["end_time"],
                "user_id": int(r["user_id"]),
                "user_email": r["user_email"],
                "user_name": r["user_name"],
                "status": r["status"],
                "notes": r["notes"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def transition_booking_status(
        self,
        *,
        booking_id: int,
        target_status: BookingStatus,
        actor: AuthenticatedUser,
    ) -> dict[str, Any]:
        """Validate RBAC + FSM transition, update booking, release slot if cancelled, and log audit."""
        now_iso = _utc_now_iso()

        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                """
                SELECT
                    b.id, b.slot_id, b.user_id, b.status, b.notes, b.created_at, b.updated_at,
                    ts.service_id, s.name AS service_name, ts.start_time, ts.end_time,
                    u.email AS user_email, u.full_name AS user_name
                FROM bookings b
                JOIN time_slots ts ON ts.id = b.slot_id
                JOIN services s ON s.id = ts.service_id
                JOIN users u ON u.id = b.user_id
                WHERE b.id = ?
                """,
                (booking_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Booking id={booking_id} not found")

            try:
                prev_state, next_state = validate_booking_transition(
                    current_status=row["status"],
                    target_status=target_status,
                    actor_role=actor.role,
                    actor_user_id=actor.id,
                    booking_owner_id=int(row["user_id"]),
                )
            except TransitionPermissionError as exc:
                raise ForbiddenError(str(exc)) from exc
            except InvalidStateTransitionError as exc:
                raise ConflictError(str(exc)) from exc

            conn.execute(
                "UPDATE bookings SET status = ?, updated_at = ? WHERE id = ?",
                (next_state.value, now_iso, booking_id),
            )

            released_slot = False
            if should_release_slot_capacity(prev_state, next_state):
                conn.execute(
                    """
                    UPDATE time_slots
                    SET booked_count = MAX(0, booked_count - 1),
                        version = version + 1
                    WHERE id = ?
                    """,
                    (int(row["slot_id"]),),
                )
                released_slot = True

            detail = (
                f"Booking id={booking_id} transitioned {prev_state.value} -> {next_state.value}"
                + (" (slot capacity released)" if released_slot else "")
            )
            conn.execute(
                """
                INSERT INTO audit_logs (
                    actor_email, role, action, booking_id,
                    previous_state, new_state, detail, timestamp
                )
                VALUES (?, ?, 'BOOKING_STATUS_UPDATED', ?, ?, ?, ?, ?)
                """,
                (
                    actor.email,
                    actor.role.value,
                    booking_id,
                    prev_state.value,
                    next_state.value,
                    detail,
                    now_iso,
                ),
            )

            return {
                "id": int(row["id"]),
                "slot_id": int(row["slot_id"]),
                "service_id": int(row["service_id"]),
                "service_name": row["service_name"],
                "start_time": row["start_time"],
                "end_time": row["end_time"],
                "user_id": int(row["user_id"]),
                "user_email": row["user_email"],
                "user_name": row["user_name"],
                "status": next_state.value,
                "notes": row["notes"],
                "created_at": row["created_at"],
                "updated_at": now_iso,
            }

    def get_telemetry(self, *, audit_limit: int = 25) -> dict[str, Any]:
        """Return live operational KPIs, 409 collision count, and recent audit trail."""
        with self.db.read_connection() as conn:
            total_users = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
            open_slots = int(
                conn.execute(
                    "SELECT COUNT(*) FROM time_slots WHERE booked_count < capacity"
                ).fetchone()[0]
            )
            full_slots = int(
                conn.execute(
                    "SELECT COUNT(*) FROM time_slots WHERE booked_count >= capacity"
                ).fetchone()[0]
            )
            active_bookings = int(
                conn.execute(
                    "SELECT COUNT(*) FROM bookings WHERE status IN ('PENDING', 'CONFIRMED')"
                ).fetchone()[0]
            )
            confirmed_bookings = int(
                conn.execute(
                    "SELECT COUNT(*) FROM bookings WHERE status = 'CONFIRMED'"
                ).fetchone()[0]
            )
            completed_bookings = int(
                conn.execute(
                    "SELECT COUNT(*) FROM bookings WHERE status = 'COMPLETED'"
                ).fetchone()[0]
            )
            cancelled_bookings = int(
                conn.execute(
                    "SELECT COUNT(*) FROM bookings WHERE status = 'CANCELLED'"
                ).fetchone()[0]
            )
            conflict_row = conn.execute(
                "SELECT value FROM telemetry_counters WHERE key = 'blocked_conflicts_409'"
            ).fetchone()
            blocked_conflicts = int(conflict_row["value"]) if conflict_row else 0

            audit_total = int(conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0])
            audit_rows = conn.execute(
                """
                SELECT id, actor_email, role, action, booking_id,
                       previous_state, new_state, detail, timestamp
                FROM audit_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (audit_limit,),
            ).fetchall()

        return {
            "total_users": total_users,
            "open_slots": open_slots,
            "full_slots": full_slots,
            "active_bookings": active_bookings,
            "confirmed_bookings": confirmed_bookings,
            "completed_bookings": completed_bookings,
            "cancelled_bookings": cancelled_bookings,
            "blocked_conflicts_409": blocked_conflicts,
            "total_audit_events": audit_total,
            "recent_audit_logs": [
                {
                    "id": int(a["id"]),
                    "actor_email": a["actor_email"],
                    "role": a["role"],
                    "action": a["action"],
                    "booking_id": int(a["booking_id"]) if a["booking_id"] is not None else None,
                    "previous_state": a["previous_state"],
                    "new_state": a["new_state"],
                    "detail": a["detail"],
                    "timestamp": a["timestamp"],
                }
                for a in audit_rows
            ],
        }
