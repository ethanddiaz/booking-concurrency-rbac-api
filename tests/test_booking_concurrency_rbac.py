"""Comprehensive pytest suite for JWT Auth, RBAC, FSM transitions, and multi-threaded concurrency."""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from src.security import create_access_token


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Provide an isolated FastAPI TestClient backed by a temporary SQLite database."""
    db_file = tmp_path / "test_booking.db"
    test_app = create_app(db_path=db_file)
    return TestClient(test_app)


def _login(client: TestClient, email: str, password: str) -> dict:
    resp = client.post("/api/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_ui_and_telemetry_smoke(client: TestClient) -> None:
    """Verify GET / returns valid Dark Mode HTML and GET /api/telemetry returns seeded metrics."""
    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert "Booking, RBAC &amp; Concurrency Control Console" in home.text
    assert "cdn.tailwindcss.com" not in home.text

    telemetry = client.get("/api/telemetry")
    assert telemetry.status_code == 200
    assert "no-store" in telemetry.headers.get("cache-control", "")
    data = telemetry.json()
    assert data["total_users"] == 3
    assert data["open_slots"] == 8
    assert data["full_slots"] == 0
    assert data["blocked_conflicts_409"] == 0
    assert data["total_audit_events"] >= 1

    services = client.get("/api/services")
    assert services.status_code == 200
    assert len(services.json()) == 3

    slots = client.get("/api/slots")
    assert slots.status_code == 200
    slot_list = slots.json()
    assert len(slot_list) == 8
    assert any(s["capacity"] == 1 for s in slot_list)


def test_auth_registration_login_and_jwt_rejection(client: TestClient) -> None:
    """Verify client registration, duplicate conflict (409), login (401), and invalid JWT rejection."""
    reg = client.post(
        "/api/auth/register",
        json={
            "email": "newclient@example.com",
            "full_name": "New Client",
            "password": "StrongPassword1!",
        },
    )
    assert reg.status_code == 201
    assert reg.json()["role"] == "CLIENT"

    dup = client.post(
        "/api/auth/register",
        json={
            "email": "newclient@example.com",
            "full_name": "Duplicate Client",
            "password": "StrongPassword1!",
        },
    )
    assert dup.status_code == 409

    bad_login = client.post(
        "/api/auth/login",
        json={"email": "newclient@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    # Missing token -> 401
    unauth = client.get("/api/bookings")
    assert unauth.status_code == 401

    # Tampered token -> 401
    tampered = client.get("/api/bookings", headers=_auth_header("invalid.jwt.token"))
    assert tampered.status_code == 401

    # Expired token -> 401
    expired_token = create_access_token(
        user_id=3,
        email="client@demo.com",
        full_name="Aria Chen (Client)",
        role="CLIENT",
        expires_minutes=-5,
    )
    expired_resp = client.get("/api/bookings", headers=_auth_header(expired_token))
    assert expired_resp.status_code == 401


def test_rbac_enforcement_across_roles(client: TestClient) -> None:
    """Verify least-privilege RBAC boundaries (403 Forbidden) for CLIENT, STAFF, and ADMIN."""
    admin_token = _login(client, "admin@demo.com", "Admin123!")["access_token"]
    staff_token = _login(client, "staff@demo.com", "Staff123!")["access_token"]
    client_token = _login(client, "client@demo.com", "Client123!")["access_token"]

    svc_payload = {
        "name": "Load Testing Workshop",
        "description": "Stress testing API endpoints under concurrent bursts.",
        "duration_minutes": 60,
        "price": 220.0,
    }

    # CLIENT and STAFF cannot create services
    assert (
        client.post("/api/services", json=svc_payload, headers=_auth_header(client_token)).status_code
        == 403
    )
    assert (
        client.post("/api/services", json=svc_payload, headers=_auth_header(staff_token)).status_code
        == 403
    )
    # ADMIN can create services
    created_svc = client.post("/api/services", json=svc_payload, headers=_auth_header(admin_token))
    assert created_svc.status_code == 201
    svc_id = created_svc.json()["id"]

    slot_payload = {
        "service_id": svc_id,
        "start_time": (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat(),
        "capacity": 2,
    }
    # CLIENT cannot create slots
    assert (
        client.post("/api/slots", json=slot_payload, headers=_auth_header(client_token)).status_code
        == 403
    )
    # STAFF and ADMIN can create slots
    assert (
        client.post("/api/slots", json=slot_payload, headers=_auth_header(staff_token)).status_code
        == 201
    )
    assert (
        client.post("/api/slots", json=slot_payload, headers=_auth_header(admin_token)).status_code
        == 201
    )


def test_multithreaded_concurrent_double_booking_prevention(client: TestClient) -> None:
    """Fire 10 parallel threads against a 1-capacity slot; assert strictly 1 success (201) and 9 conflicts (409)."""
    staff_token = _login(client, "staff@demo.com", "Staff123!")["access_token"]
    client_token = _login(client, "client@demo.com", "Client123!")["access_token"]

    # Create a dedicated capacity=1 slot for the collision test
    slot_resp = client.post(
        "/api/slots",
        json={
            "service_id": 1,
            "start_time": (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat(),
            "capacity": 1,
        },
        headers=_auth_header(staff_token),
    )
    assert slot_resp.status_code == 201
    slot_id = slot_resp.json()["id"]

    thread_count = 10
    barrier = threading.Barrier(thread_count)

    def attempt_book(worker_idx: int) -> int:
        barrier.wait(timeout=10)
        resp = client.post(
            "/api/bookings",
            json={"slot_id": slot_id, "notes": f"Concurrent thread {worker_idx}"},
            headers=_auth_header(client_token),
        )
        return resp.status_code

    with ThreadPoolExecutor(max_workers=thread_count) as pool:
        statuses = list(pool.map(attempt_book, range(thread_count)))

    assert statuses.count(201) == 1, f"Expected exactly 1 winner, got statuses={statuses}"
    assert statuses.count(409) == 9, f"Expected exactly 9 conflicts, got statuses={statuses}"

    # Verify slot integrity: booked_count never exceeds capacity
    slots = client.get("/api/slots").json()
    target_slot = next(s for s in slots if s["id"] == slot_id)
    assert target_slot["capacity"] == 1
    assert target_slot["booked_count"] == 1
    assert target_slot["available_spots"] == 0
    assert target_slot["status"] == "FULL"
    assert target_slot["version"] == 2

    # Verify telemetry logged all 9 blocked 409 collisions
    telemetry = client.get("/api/telemetry").json()
    assert telemetry["blocked_conflicts_409"] >= 9


def test_state_machine_transitions_ownership_and_capacity_release(client: TestClient) -> None:
    """Verify valid FSM edges, 409 on illegal transitions, ownership checks, and capacity restoration."""
    staff_token = _login(client, "staff@demo.com", "Staff123!")["access_token"]
    admin_token = _login(client, "admin@demo.com", "Admin123!")["access_token"]
    client_token = _login(client, "client@demo.com", "Client123!")["access_token"]

    # Register a second client to verify isolation & ownership enforcement
    client.post(
        "/api/auth/register",
        json={
            "email": "other@example.com",
            "full_name": "Other Client",
            "password": "OtherPassword1!",
        },
    )
    other_token = _login(client, "other@example.com", "OtherPassword1!")["access_token"]

    # Pick a 1-capacity seeded slot
    slots = client.get("/api/slots").json()
    one_cap_slots = [s for s in slots if s["capacity"] == 1 and s["status"] == "OPEN"]
    assert len(one_cap_slots) >= 2
    slot_a_id = one_cap_slots[0]["id"]
    slot_b_id = one_cap_slots[1]["id"]

    # 1. Happy path: PENDING -> CONFIRMED -> COMPLETED
    b1 = client.post(
        "/api/bookings",
        json={"slot_id": slot_a_id, "notes": "Lifecycle test"},
        headers=_auth_header(client_token),
    )
    assert b1.status_code == 201
    b1_id = b1.json()["id"]
    assert b1.json()["status"] == "PENDING"

    # Illegal shortcut PENDING -> COMPLETED must return 409
    shortcut = client.patch(
        f"/api/bookings/{b1_id}/status",
        json={"status": "COMPLETED"},
        headers=_auth_header(staff_token),
    )
    assert shortcut.status_code == 409

    # CLIENT cannot confirm their own booking -> 403
    client_confirm = client.patch(
        f"/api/bookings/{b1_id}/status",
        json={"status": "CONFIRMED"},
        headers=_auth_header(client_token),
    )
    assert client_confirm.status_code == 403

    # STAFF confirms and completes
    confirmed = client.patch(
        f"/api/bookings/{b1_id}/status",
        json={"status": "CONFIRMED"},
        headers=_auth_header(staff_token),
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["status"] == "CONFIRMED"

    completed = client.patch(
        f"/api/bookings/{b1_id}/status",
        json={"status": "COMPLETED"},
        headers=_auth_header(staff_token),
    )
    assert completed.status_code == 200
    assert completed.json()["status"] == "COMPLETED"

    # Terminal COMPLETED -> CANCELLED rejected with 409
    post_complete = client.patch(
        f"/api/bookings/{b1_id}/status",
        json={"status": "CANCELLED"},
        headers=_auth_header(admin_token),
    )
    assert post_complete.status_code == 409

    # 2. Cancellation & slot capacity release
    b2 = client.post(
        "/api/bookings",
        json={"slot_id": slot_b_id, "notes": "Will cancel"},
        headers=_auth_header(client_token),
    )
    assert b2.status_code == 201
    b2_id = b2.json()["id"]

    # Other client cannot see or cancel client@demo.com's booking
    other_list = client.get("/api/bookings", headers=_auth_header(other_token)).json()
    assert all(b["id"] != b2_id for b in other_list)
    other_cancel = client.patch(
        f"/api/bookings/{b2_id}/status",
        json={"status": "CANCELLED"},
        headers=_auth_header(other_token),
    )
    assert other_cancel.status_code == 403

    # Owner cancels -> 200 OK and slot capacity is restored
    cancelled = client.patch(
        f"/api/bookings/{b2_id}/status",
        json={"status": "CANCELLED"},
        headers=_auth_header(client_token),
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "CANCELLED"

    # Reject CANCELLED -> CONFIRMED with 409 Conflict
    reopen = client.patch(
        f"/api/bookings/{b2_id}/status",
        json={"status": "CONFIRMED"},
        headers=_auth_header(admin_token),
    )
    assert reopen.status_code == 409

    # Slot capacity was released, so another client can now book slot_b_id
    updated_slot_b = next(s for s in client.get("/api/slots").json() if s["id"] == slot_b_id)
    assert updated_slot_b["booked_count"] == 0
    assert updated_slot_b["available_spots"] == 1
    assert updated_slot_b["status"] == "OPEN"

    rebook = client.post(
        "/api/bookings",
        json={"slot_id": slot_b_id, "notes": "Rebooked after cancellation"},
        headers=_auth_header(other_token),
    )
    assert rebook.status_code == 201
