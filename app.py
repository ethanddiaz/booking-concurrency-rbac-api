"""FastAPI entrypoint, REST endpoints, OpenAPI BearerAuth docs, and Dark Mode interactive UI."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from src.database import DatabaseManager
from src.security import AuthenticatedUser, Role, get_current_user, require_roles
from src.service import BookingService, DomainError
from src.state_machine import BookingStatus

_EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class RegisterRequest(BaseModel):
    email: str = Field(..., pattern=_EMAIL_PATTERN, max_length=160)
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., pattern=_EMAIL_PATTERN, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)


class CreateServiceRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    description: str = Field(..., min_length=4, max_length=500)
    duration_minutes: int = Field(..., ge=5, le=480)
    price: float = Field(..., ge=0.0, le=100000.0)


class CreateSlotRequest(BaseModel):
    service_id: int = Field(..., ge=1)
    start_time: datetime
    capacity: int = Field(..., ge=1, le=500)
    staff_id: int | None = Field(default=None, ge=1)


class CreateBookingRequest(BaseModel):
    slot_id: int = Field(..., ge=1)
    notes: str | None = Field(default=None, max_length=500)


class UpdateBookingStatusRequest(BaseModel):
    status: BookingStatus


def create_app(db_path: str | Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application with isolated or default SQLite storage."""
    db_manager = DatabaseManager(db_path=db_path)
    booking_service = BookingService(db_manager)
    booking_service.seed_demo_data()

    application = FastAPI(
        title="Booking, RBAC & Concurrency Control API",
        version="1.0.0",
        description=(
            "Production-grade Appointment & Resource Booking Backend demonstrating "
            "PBKDF2 + HS256 JWT authentication, Role-Based Access Control (ADMIN / STAFF / CLIENT), "
            "strict Finite State Machine transitions, and atomic SQLite BEGIN IMMEDIATE + "
            "optimistic version locking for double-booking prevention."
        ),
    )
    application.state.db = db_manager
    application.state.service = booking_service

    @application.middleware("http")
    async def attach_no_cache_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    @application.exception_handler(DomainError)
    async def domain_error_handler(_request: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message},
        )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def serve_console() -> HTMLResponse:
        return HTMLResponse(content=_CONSOLE_HTML, status_code=status.HTTP_200_OK)

    @application.post(
        "/api/auth/register",
        status_code=status.HTTP_201_CREATED,
        tags=["Authentication"],
        summary="Register a new CLIENT account",
    )
    async def register_user(payload: RegisterRequest) -> dict[str, Any]:
        return booking_service.register_client(
            email=payload.email,
            full_name=payload.full_name,
            password=payload.password,
        )

    @application.post(
        "/api/auth/login",
        status_code=status.HTTP_200_OK,
        tags=["Authentication"],
        summary="Authenticate user and issue JWT Bearer token",
    )
    async def login_user(payload: LoginRequest) -> dict[str, Any]:
        return booking_service.authenticate_user(
            email=payload.email,
            password=payload.password,
        )

    @application.get(
        "/api/services",
        status_code=status.HTTP_200_OK,
        tags=["Services"],
        summary="List all bookable services",
    )
    async def get_services() -> list[dict[str, Any]]:
        return booking_service.list_services()

    @application.post(
        "/api/services",
        status_code=status.HTTP_201_CREATED,
        tags=["Services"],
        summary="Create a new bookable service (ADMIN only)",
    )
    async def post_service(
        payload: CreateServiceRequest,
        actor: AuthenticatedUser = Depends(require_roles(Role.ADMIN)),
    ) -> dict[str, Any]:
        return booking_service.create_service(
            name=payload.name,
            description=payload.description,
            duration_minutes=payload.duration_minutes,
            price=payload.price,
            actor=actor,
        )

    @application.get(
        "/api/slots",
        status_code=status.HTTP_200_OK,
        tags=["Time Slots"],
        summary="List time slots with capacity, optimistic version, and OPEN/FULL status",
    )
    async def get_slots() -> list[dict[str, Any]]:
        return booking_service.list_slots()

    @application.post(
        "/api/slots",
        status_code=status.HTTP_201_CREATED,
        tags=["Time Slots"],
        summary="Create a bookable time slot (ADMIN or STAFF only)",
    )
    async def post_slot(
        payload: CreateSlotRequest,
        actor: AuthenticatedUser = Depends(require_roles(Role.ADMIN, Role.STAFF)),
    ) -> dict[str, Any]:
        return booking_service.create_slot(
            service_id=payload.service_id,
            start_time=payload.start_time,
            capacity=payload.capacity,
            staff_id=payload.staff_id,
            actor=actor,
        )

    @application.post(
        "/api/bookings",
        status_code=status.HTTP_201_CREATED,
        tags=["Bookings"],
        summary="Atomically book an open time slot (409 Conflict on exhaustion/race)",
    )
    async def post_booking(
        payload: CreateBookingRequest,
        actor: AuthenticatedUser = Depends(get_current_user),
    ) -> dict[str, Any]:
        return booking_service.create_booking(
            slot_id=payload.slot_id,
            notes=payload.notes,
            actor=actor,
        )

    @application.get(
        "/api/bookings",
        status_code=status.HTTP_200_OK,
        tags=["Bookings"],
        summary="List bookings (all for ADMIN/STAFF, personal only for CLIENT)",
    )
    async def get_bookings(
        actor: AuthenticatedUser = Depends(get_current_user),
    ) -> list[dict[str, Any]]:
        return booking_service.list_bookings(actor=actor)

    @application.patch(
        "/api/bookings/{booking_id}/status",
        status_code=status.HTTP_200_OK,
        tags=["Bookings"],
        summary="Transition booking lifecycle state enforcing RBAC and FSM rules",
    )
    async def patch_booking_status(
        booking_id: int,
        payload: UpdateBookingStatusRequest,
        actor: AuthenticatedUser = Depends(get_current_user),
    ) -> dict[str, Any]:
        return booking_service.transition_booking_status(
            booking_id=booking_id,
            target_status=payload.status,
            actor=actor,
        )

    @application.get(
        "/api/telemetry",
        status_code=status.HTTP_200_OK,
        tags=["Telemetry"],
        summary="Live operational metrics, 409 collision counter, and audit trail",
    )
    async def get_telemetry() -> dict[str, Any]:
        return booking_service.get_telemetry()

    return application


_CONSOLE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Booking, RBAC &amp; Concurrency Control Console</title>
  <style>
    :root {
      --bg-canvas: #090D16;
      --bg-card: #121A2E;
      --bg-elevated: #17213B;
      --bg-input: #0D1424;
      --border: rgba(148, 163, 184, 0.14);
      --border-strong: rgba(148, 163, 184, 0.28);
      --text-primary: #F1F5F9;
      --text-secondary: #94A3B8;
      --text-muted: #64748B;
      --emerald: #10B981;
      --emerald-soft: rgba(16, 185, 129, 0.14);
      --cyan: #38BDF8;
      --cyan-soft: rgba(56, 189, 248, 0.14);
      --gold: #F2C811;
      --gold-soft: rgba(242, 200, 17, 0.14);
      --rose: #F43F5E;
      --rose-soft: rgba(244, 63, 94, 0.14);
      --radius: 12px;
      --radius-sm: 8px;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.08), transparent 36%),
                  radial-gradient(circle at top left, rgba(16, 185, 129, 0.06), transparent 32%),
                  var(--bg-canvas);
      color: var(--text-primary);
      line-height: 1.5;
      min-height: 100vh;
    }

    .container {
      max-width: 1380px;
      margin: 0 auto;
      padding: 24px 20px 56px;
    }

    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      margin-bottom: 24px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--border);
    }

    .brand-title {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-badge {
      background: linear-gradient(135deg, var(--cyan-soft), var(--emerald-soft));
      border: 1px solid rgba(56, 189, 248, 0.35);
      color: var(--cyan);
      padding: 6px 10px;
      border-radius: 8px;
      font-weight: 700;
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    h1 {
      font-size: 22px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .subtitle {
      color: var(--text-secondary);
      font-size: 13px;
      margin-top: 2px;
    }

    .header-actions {
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
    }

    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 9px 14px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: var(--bg-elevated);
      color: var(--text-primary);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.12s ease, border-color 0.15s ease, background 0.15s ease;
      text-decoration: none;
    }

    .btn:hover:not(:disabled) {
      transform: translateY(-1px);
      border-color: var(--cyan);
    }

    .btn:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }

    .btn-primary {
      background: linear-gradient(135deg, #0EA5E9, #0284C7);
      border-color: rgba(56, 189, 248, 0.5);
      color: #FFFFFF;
    }

    .btn-emerald {
      background: var(--emerald-soft);
      border-color: rgba(16, 185, 129, 0.45);
      color: var(--emerald);
    }

    .btn-gold {
      background: var(--gold-soft);
      border-color: rgba(242, 200, 17, 0.45);
      color: var(--gold);
    }

    .btn-rose {
      background: var(--rose-soft);
      border-color: rgba(244, 63, 94, 0.45);
      color: var(--rose);
    }

    .btn-sm {
      padding: 5px 10px;
      font-size: 12px;
    }

    /* Telemetry Strip */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }

    .kpi-card {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 18px;
      position: relative;
      overflow: hidden;
    }

    .kpi-label {
      font-size: 12px;
      color: var(--text-secondary);
      text-transform: uppercase;
      letter-spacing: 0.06em;
      font-weight: 600;
    }

    .kpi-value {
      font-size: 28px;
      font-weight: 800;
      margin-top: 6px;
      font-variant-numeric: tabular-nums;
    }

    .kpi-sub {
      font-size: 12px;
      color: var(--text-muted);
      margin-top: 4px;
    }

    .kpi-cyan { color: var(--cyan); }
    .kpi-emerald { color: var(--emerald); }
    .kpi-rose { color: var(--rose); }
    .kpi-gold { color: var(--gold); }

    /* Two-column top workbench */
    .workbench-grid {
      display: grid;
      grid-template-columns: 1fr 1.25fr;
      gap: 18px;
      margin-bottom: 22px;
    }

    .card {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 20px;
    }

    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 14px;
    }

    .card-title {
      font-size: 15px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      border: 1px solid transparent;
    }

    .pill-admin { background: var(--gold-soft); color: var(--gold); border-color: rgba(242, 200, 17, 0.35); }
    .pill-staff { background: var(--cyan-soft); color: var(--cyan); border-color: rgba(56, 189, 248, 0.35); }
    .pill-client { background: var(--emerald-soft); color: var(--emerald); border-color: rgba(16, 185, 129, 0.35); }
    .pill-anon { background: rgba(100, 116, 139, 0.16); color: var(--text-secondary); border-color: var(--border); }

    .pill-open { background: var(--emerald-soft); color: var(--emerald); border-color: rgba(16, 185, 129, 0.35); }
    .pill-full { background: var(--rose-soft); color: var(--rose); border-color: rgba(244, 63, 94, 0.35); }
    .pill-pending { background: var(--gold-soft); color: var(--gold); border-color: rgba(242, 200, 17, 0.35); }
    .pill-confirmed { background: var(--cyan-soft); color: var(--cyan); border-color: rgba(56, 189, 248, 0.35); }
    .pill-completed { background: var(--emerald-soft); color: var(--emerald); border-color: rgba(16, 185, 129, 0.35); }
    .pill-cancelled { background: var(--rose-soft); color: var(--rose); border-color: rgba(244, 63, 94, 0.35); }

    .role-buttons {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }

    .role-btn {
      text-align: left;
      padding: 10px 12px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg-input);
      color: var(--text-primary);
      cursor: pointer;
      transition: border-color 0.15s ease, background 0.15s ease;
    }

    .role-btn:hover { border-color: var(--cyan); }
    .role-btn strong { display: block; font-size: 13px; }
    .role-btn span { display: block; font-size: 11px; color: var(--text-secondary); margin-top: 2px; }

    .token-box {
      background: var(--bg-input);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 10px 12px;
      font-size: 12px;
      margin-bottom: 12px;
    }

    .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    .token-preview {
      color: var(--cyan);
      word-break: break-all;
      font-size: 11px;
      margin-top: 4px;
    }

    .form-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-bottom: 8px;
    }

    input, select {
      width: 100%;
      padding: 8px 10px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: var(--bg-input);
      color: var(--text-primary);
      font-size: 13px;
      outline: none;
    }

    input:focus, select:focus {
      border-color: var(--cyan);
    }

    .sandbox-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 12px;
    }

    .console-log {
      background: #060910;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 12px;
      height: 215px;
      overflow-y: auto;
      font-size: 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    .log-line {
      padding: 3px 0;
      border-bottom: 1px dashed rgba(148, 163, 184, 0.08);
    }

    .log-ok { color: var(--emerald); }
    .log-warn { color: var(--gold); }
    .log-err { color: var(--rose); }
    .log-info { color: var(--cyan); }

    /* Tables */
    .stack {
      display: flex;
      flex-direction: column;
      gap: 18px;
    }

    .table-wrap {
      overflow-x: auto;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }

    th {
      text-align: left;
      padding: 10px 10px;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-secondary);
      border-bottom: 1px solid var(--border-strong);
      white-space: nowrap;
    }

    td {
      padding: 10px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }

    tr:hover td {
      background: rgba(255, 255, 255, 0.02);
    }

    .cap-bar-wrap {
      width: 90px;
      height: 6px;
      background: rgba(148, 163, 184, 0.16);
      border-radius: 999px;
      overflow: hidden;
      margin-top: 4px;
    }

    .cap-bar {
      height: 100%;
      background: var(--emerald);
      transition: width 0.2s ease;
    }

    .cap-bar.full { background: var(--rose); }

    .inline-forms {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin-top: 14px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
    }

    .mini-panel {
      background: var(--bg-input);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 12px;
    }

    .mini-panel h3 {
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-secondary);
      margin-bottom: 8px;
    }

    .toast {
      position: fixed;
      right: 20px;
      bottom: 20px;
      background: var(--bg-elevated);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      padding: 12px 16px;
      font-size: 13px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
      z-index: 50;
      display: none;
      max-width: 420px;
    }

    @media (max-width: 980px) {
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .workbench-grid { grid-template-columns: 1fr; }
      .inline-forms { grid-template-columns: 1fr; }
    }

    @media (max-width: 560px) {
      .kpi-grid { grid-template-columns: 1fr; }
      .role-buttons { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <div class="brand-title">
          <span class="brand-badge">FastAPI · SQLite WAL · Optimistic CAS</span>
          <h1>Booking, RBAC &amp; Concurrency Control Console</h1>
        </div>
        <p class="subtitle">
          JWT HS256 Auth · Least-Privilege RBAC · Strict Finite State Machine · Atomic Double-Booking Guard
        </p>
      </div>
      <div class="header-actions">
        <a class="btn" href="/docs" target="_blank" rel="noopener">OpenAPI / Swagger Docs</a>
        <button class="btn" onclick="refreshAll()">Refresh State</button>
      </div>
    </header>

    <!-- 1. Live System Telemetry Strip -->
    <section class="kpi-grid" aria-label="Live System Telemetry">
      <div class="kpi-card">
        <div class="kpi-label">Open Slots</div>
        <div class="kpi-value kpi-emerald" id="kpi-open-slots">-</div>
        <div class="kpi-sub" id="kpi-full-slots">Full slots: -</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Confirmed Bookings</div>
        <div class="kpi-value kpi-cyan" id="kpi-confirmed-bookings">-</div>
        <div class="kpi-sub" id="kpi-active-bookings">Active (Pending+Confirmed): -</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Concurrency Conflicts Blocked (409)</div>
        <div class="kpi-value kpi-rose" id="kpi-conflicts">-</div>
        <div class="kpi-sub">Optimistic version CAS + BEGIN IMMEDIATE</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Audit Events Logged</div>
        <div class="kpi-value kpi-gold" id="kpi-audit-events">-</div>
        <div class="kpi-sub" id="kpi-users">Registered accounts: -</div>
      </div>
    </section>

    <!-- 2. Auth Switcher & Recruiter Sandbox -->
    <section class="workbench-grid">
      <!-- Auth & Role Panel -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">One-Click Role Switcher &amp; JWT Auth</div>
          <span class="pill pill-anon" id="active-role-pill">ANONYMOUS</span>
        </div>

        <div class="role-buttons">
          <button class="role-btn" onclick="quickLogin('admin@demo.com', 'Admin123!')">
            <strong style="color: var(--gold);">ADMIN</strong>
            <span>admin@demo.com<br/>Admin123!</span>
          </button>
          <button class="role-btn" onclick="quickLogin('staff@demo.com', 'Staff123!')">
            <strong style="color: var(--cyan);">STAFF</strong>
            <span>staff@demo.com<br/>Staff123!</span>
          </button>
          <button class="role-btn" onclick="quickLogin('client@demo.com', 'Client123!')">
            <strong style="color: var(--emerald);">CLIENT</strong>
            <span>client@demo.com<br/>Client123!</span>
          </button>
        </div>

        <div class="token-box">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span id="active-user-label">Not signed in</span>
            <button class="btn btn-sm" onclick="logout()">Sign Out</button>
          </div>
          <div class="token-preview mono" id="jwt-preview">No active JWT token</div>
          <div style="color: var(--text-muted); margin-top: 6px; font-size: 11px;" id="role-permissions-text">
            Permissions: Browse public services &amp; open time slots.
          </div>
        </div>

        <div class="form-row">
          <input type="email" id="custom-email" placeholder="Email (login or register)" />
          <input type="password" id="custom-password" placeholder="Password (min 6 chars)" />
        </div>
        <div class="form-row">
          <input type="text" id="custom-name" placeholder="Full Name (for Register)" />
          <div style="display:flex; gap:8px;">
            <button class="btn btn-primary" style="flex:1;" onclick="customLogin()">Login</button>
            <button class="btn btn-emerald" style="flex:1;" onclick="customRegister()">Register Client</button>
          </div>
        </div>
      </div>

      <!-- Concurrency & RBAC Test Lab -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">Interactive Concurrency &amp; RBAC Test Lab</div>
          <span class="pill pill-confirmed">Recruiter Sandbox</span>
        </div>

        <div class="form-row" style="grid-template-columns: 1.5fr 1fr; margin-bottom: 10px;">
          <select id="collision-slot-select" aria-label="Target 1-capacity slot for race test"></select>
          <button class="btn btn-sm" onclick="spawnCollisionSlot()">+ Spawn Fresh 1-Cap Slot (Admin/Staff)</button>
        </div>

        <div class="sandbox-actions">
          <button class="btn btn-gold" onclick="simulateDoubleBooking()">
            ⚡ Simulate Concurrent Double-Booking (10 Parallel Threads)
          </button>
          <button class="btn btn-rose" onclick="testRbacBoundary()">
            🛡️ Test RBAC Boundary (Client -&gt; POST /api/services)
          </button>
        </div>

        <div class="console-log" id="lab-console">
          <div class="log-line log-info">[READY] Click "Simulate Concurrent Double-Booking" to fire 10 parallel Promise.all() POST /api/bookings calls against a 1-capacity slot.</div>
        </div>
      </div>
    </section>

    <!-- 3. Live Slots, Bookings, Services & Audit Trail -->
    <section class="stack">
      <!-- Time Slots Manager -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">Bookable Time Slots &amp; Optimistic Lock Versions</div>
          <span style="font-size:12px; color: var(--text-secondary);">Atomic CAS prevents booked_count &gt; capacity</span>
        </div>

        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Slot ID</th>
                <th>Service</th>
                <th>Window (UTC)</th>
                <th>Capacity</th>
                <th>Version</th>
                <th>Status</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody id="slots-tbody"></tbody>
          </table>
        </div>

        <div class="inline-forms" id="admin-staff-forms">
          <div class="mini-panel">
            <h3>Create Service (ADMIN only)</h3>
            <div class="form-row">
              <input type="text" id="new-svc-name" placeholder="Service name" />
              <input type="number" id="new-svc-duration" placeholder="Duration (min)" value="45" />
            </div>
            <div class="form-row">
              <input type="text" id="new-svc-desc" placeholder="Description" />
              <div style="display:flex; gap:8px;">
                <input type="number" id="new-svc-price" placeholder="Price ($)" value="150" step="10" />
                <button class="btn btn-gold btn-sm" onclick="createService()">Create</button>
              </div>
            </div>
          </div>

          <div class="mini-panel">
            <h3>Create Time Slot (ADMIN / STAFF)</h3>
            <div class="form-row">
              <select id="new-slot-service"></select>
              <input type="number" id="new-slot-capacity" placeholder="Capacity" value="1" min="1" />
            </div>
            <div class="form-row">
              <input type="datetime-local" id="new-slot-start" />
              <button class="btn btn-primary btn-sm" onclick="createSlot()">Add Slot</button>
            </div>
          </div>
        </div>
      </div>

      <!-- Bookings & Finite State Machine Manager -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">Bookings &amp; Finite State Machine Transitions</div>
          <span style="font-size:12px; color: var(--text-secondary);">
            PENDING -&gt; CONFIRMED -&gt; COMPLETED | CANCELLED (releases slot capacity)
          </span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Booking ID</th>
                <th>Service</th>
                <th>Client</th>
                <th>Slot</th>
                <th>State</th>
                <th>FSM Transitions</th>
              </tr>
            </thead>
            <tbody id="bookings-tbody"></tbody>
          </table>
        </div>
      </div>

      <!-- Live Audit Trail -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">Immutable Audit Trail</div>
          <span style="font-size:12px; color: var(--text-secondary);">Every booking mutation &amp; blocked 409 collision</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Timestamp</th>
                <th>Actor</th>
                <th>Role</th>
                <th>Action</th>
                <th>Transition</th>
                <th>Detail</th>
              </tr>
            </thead>
            <tbody id="audit-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </div>

  <div class="toast" id="toast"></div>

  <script>
    const state = {
      token: localStorage.getItem("booking_jwt") || null,
      user: JSON.parse(localStorage.getItem("booking_user") || "null"),
      services: [],
      slots: [],
      bookings: [],
      telemetry: null,
    };

    const ROLE_PERMISSIONS = {
      ADMIN: "Permissions: Manage services & slots, view all bookings, inspect audit logs, transition any state.",
      STAFF: "Permissions: Create time slots, view all bookings, confirm/complete/cancel bookings.",
      CLIENT: "Permissions: Browse services & slots, book open slots, view & cancel own bookings.",
    };

    function showToast(message, tone = "info") {
      const el = document.getElementById("toast");
      const colors = { ok: "#10B981", err: "#F43F5E", warn: "#F2C811", info: "#38BDF8" };
      el.style.borderColor = colors[tone] || colors.info;
      el.textContent = message;
      el.style.display = "block";
      clearTimeout(showToast._timer);
      showToast._timer = setTimeout(() => { el.style.display = "none"; }, 4000);
    }

    function appendLabLog(text, cls = "log-info") {
      const box = document.getElementById("lab-console");
      const line = document.createElement("div");
      line.className = "log-line " + cls;
      line.textContent = `[${new Date().toLocaleTimeString()}] ${text}`;
      box.prepend(line);
    }

    function authHeaders(extra = {}) {
      const headers = { "Content-Type": "application/json", ...extra };
      if (state.token) {
        headers["Authorization"] = `Bearer ${state.token}`;
      }
      return headers;
    }

    function escapeHtml(str) {
      if (str === null || str === undefined) return "";
      return String(str)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function saveSession(token, user) {
      state.token = token;
      state.user = user;
      if (token && user) {
        localStorage.setItem("booking_jwt", token);
        localStorage.setItem("booking_user", JSON.stringify(user));
      } else {
        localStorage.removeItem("booking_jwt");
        localStorage.removeItem("booking_user");
      }
      renderAuthPanel();
    }

    function renderAuthPanel() {
      const pill = document.getElementById("active-role-pill");
      const label = document.getElementById("active-user-label");
      const preview = document.getElementById("jwt-preview");
      const perms = document.getElementById("role-permissions-text");

      if (!state.user || !state.token) {
        pill.className = "pill pill-anon";
        pill.textContent = "ANONYMOUS";
        label.textContent = "Not signed in";
        preview.textContent = "No active JWT token";
        perms.textContent = "Permissions: Browse public services & open time slots.";
        return;
      }

      const role = state.user.role;
      pill.className = "pill " + (role === "ADMIN" ? "pill-admin" : role === "STAFF" ? "pill-staff" : "pill-client");
      pill.textContent = role;
      label.textContent = `${state.user.full_name} (${state.user.email})`;
      preview.textContent = `JWT: ${state.token.slice(0, 44)}...${state.token.slice(-14)}`;
      perms.textContent = ROLE_PERMISSIONS[role] || "";
    }

    async function quickLogin(email, password) {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.detail || "Login failed", "err");
        return null;
      }
      saveSession(data.access_token, data.user);
      showToast(`Signed in as ${data.user.role}: ${data.user.email}`, "ok");
      await refreshAll();
      return data;
    }

    async function customLogin() {
      const email = document.getElementById("custom-email").value.trim();
      const password = document.getElementById("custom-password").value;
      if (!email || !password) return showToast("Enter email and password", "warn");
      await quickLogin(email, password);
    }

    async function customRegister() {
      const email = document.getElementById("custom-email").value.trim();
      const password = document.getElementById("custom-password").value;
      const full_name = document.getElementById("custom-name").value.trim() || "Demo Client";
      if (!email || !password) return showToast("Enter email and password", "warn");

      const res = await fetch("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, full_name, password }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(`Register failed (${res.status}): ${data.detail}`, "err");
        return;
      }
      showToast(`Registered CLIENT ${data.email}. Logging in...`, "ok");
      await quickLogin(email, password);
    }

    function logout() {
      saveSession(null, null);
      state.bookings = [];
      renderBookings();
      showToast("Signed out", "info");
    }

    async function fetchTelemetry() {
      const res = await fetch(`/api/telemetry?_t=${Date.now()}`);
      if (!res.ok) return;
      const t = await res.json();
      state.telemetry = t;
      document.getElementById("kpi-open-slots").textContent = t.open_slots;
      document.getElementById("kpi-full-slots").textContent = `Full slots: ${t.full_slots}`;
      document.getElementById("kpi-confirmed-bookings").textContent = t.confirmed_bookings;
      document.getElementById("kpi-active-bookings").textContent = `Active (Pending+Confirmed): ${t.active_bookings}`;
      document.getElementById("kpi-conflicts").textContent = t.blocked_conflicts_409;
      document.getElementById("kpi-audit-events").textContent = t.total_audit_events;
      document.getElementById("kpi-users").textContent = `Registered accounts: ${t.total_users}`;
      renderAuditLogs(t.recent_audit_logs || []);
    }

    async function fetchServices() {
      const res = await fetch(`/api/services?_t=${Date.now()}`);
      if (!res.ok) return;
      state.services = await res.json();
      const select = document.getElementById("new-slot-service");
      select.innerHTML = state.services
        .map(s => `<option value="${s.id}">${escapeHtml(s.name)} (${s.duration_minutes}m · $${s.price})</option>`)
        .join("");
    }

    async function fetchSlots() {
      const res = await fetch(`/api/slots?_t=${Date.now()}`);
      if (!res.ok) return;
      state.slots = await res.json();
      renderSlots();
      renderCollisionSlotSelector();
    }

    async function fetchBookings() {
      if (!state.token) {
        state.bookings = [];
        renderBookings();
        return;
      }
      const res = await fetch(`/api/bookings?_t=${Date.now()}`, {
        headers: authHeaders(),
      });
      if (res.status === 401) {
        saveSession(null, null);
        return;
      }
      if (!res.ok) return;
      state.bookings = await res.json();
      renderBookings();
    }

    function renderCollisionSlotSelector() {
      const select = document.getElementById("collision-slot-select");
      const prev = select.value;
      const openSlots = state.slots.filter(s => s.status === "OPEN");
      const ordered = [...openSlots.filter(s => s.available_spots === 1), ...openSlots.filter(s => s.available_spots !== 1), ...state.slots.filter(s => s.status === "FULL")];

      if (ordered.length === 0) {
        select.innerHTML = `<option value="">No slots available</option>`;
        return;
      }
      select.innerHTML = ordered.map(s => {
        const tag = s.status === "OPEN" ? `${s.available_spots}/${s.capacity} open` : "FULL";
        return `<option value="${s.id}">Slot #${s.id} · ${escapeHtml(s.service_name)} (${tag})</option>`;
      }).join("");
      if (prev && ordered.some(s => String(s.id) === prev)) {
        select.value = prev;
      }
    }

    function renderSlots() {
      const tbody = document.getElementById("slots-tbody");
      tbody.innerHTML = state.slots.map(s => {
        const pct = Math.min(100, Math.round((s.booked_count / s.capacity) * 100));
        const isFull = s.status === "FULL";
        return `
          <tr>
            <td class="mono">#${s.id}</td>
            <td><strong>${escapeHtml(s.service_name)}</strong></td>
            <td class="mono" style="font-size:12px;">${escapeHtml(s.start_time.replace("T", " ").replace("+00:00", "Z"))}</td>
            <td>
              <span class="mono">${s.booked_count} / ${s.capacity}</span>
              <div class="cap-bar-wrap"><div class="cap-bar ${isFull ? "full" : ""}" style="width:${pct}%"></div></div>
            </td>
            <td class="mono">v${s.version}</td>
            <td><span class="pill ${isFull ? "pill-full" : "pill-open"}">${s.status}</span></td>
            <td>
              <button class="btn btn-sm btn-emerald" ${isFull ? "disabled" : ""} onclick="bookSlot(${s.id})">
                ${isFull ? "Full" : "Book Slot"}
              </button>
            </td>
          </tr>
        `;
      }).join("");
    }

    function renderBookings() {
      const tbody = document.getElementById("bookings-tbody");
      if (!state.token) {
        tbody.innerHTML = `<tr><td colspan="6" style="color:var(--text-muted);">Sign in above to view and transition bookings.</td></tr>`;
        return;
      }
      if (state.bookings.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" style="color:var(--text-muted);">No bookings found for the active role.</td></tr>`;
        return;
      }
      const role = state.user?.role;
      const canConfirmComplete = role === "ADMIN" || role === "STAFF";
      tbody.innerHTML = state.bookings.map(b => {
        const st = b.status;
        const stClass = st === "PENDING" ? "pill-pending" : st === "CONFIRMED" ? "pill-confirmed" : st === "COMPLETED" ? "pill-completed" : "pill-cancelled";
        const isTerminal = st === "COMPLETED" || st === "CANCELLED";
        return `
          <tr>
            <td class="mono">#${b.id}</td>
            <td>${escapeHtml(b.service_name)}</td>
            <td>${escapeHtml(b.user_email)}</td>
            <td class="mono">Slot #${b.slot_id}</td>
            <td><span class="pill ${stClass}">${st}</span></td>
            <td style="display:flex; gap:6px; flex-wrap:wrap;">
              ${canConfirmComplete ? `<button class="btn btn-sm btn-primary" ${st !== "PENDING" ? "disabled" : ""} onclick="transitionBooking(${b.id}, 'CONFIRMED')">Confirm</button>` : ""}
              ${canConfirmComplete ? `<button class="btn btn-sm btn-emerald" ${st !== "CONFIRMED" ? "disabled" : ""} onclick="transitionBooking(${b.id}, 'COMPLETED')">Complete</button>` : ""}
              <button class="btn btn-sm btn-rose" ${isTerminal ? "disabled" : ""} onclick="transitionBooking(${b.id}, 'CANCELLED')">Cancel</button>
              ${st === "CANCELLED" ? `<button class="btn btn-sm" title="Test invalid FSM transition (expects 409)" onclick="transitionBooking(${b.id}, 'CONFIRMED')">Test 409</button>` : ""}
            </td>
          </tr>
        `;
      }).join("");
    }

    function renderAuditLogs(logs) {
      const tbody = document.getElementById("audit-tbody");
      tbody.innerHTML = logs.map(a => `
        <tr>
          <td class="mono">#${a.id}</td>
          <td class="mono" style="font-size:11px;">${escapeHtml(a.timestamp.replace("T", " ").replace("+00:00", "Z"))}</td>
          <td>${escapeHtml(a.actor_email)}</td>
          <td><span class="pill pill-anon">${escapeHtml(a.role)}</span></td>
          <td class="mono" style="font-size:12px;">${escapeHtml(a.action)}</td>
          <td class="mono" style="font-size:12px;">${a.previous_state ? escapeHtml(a.previous_state) + " -> " : ""}${escapeHtml(a.new_state || "-")}</td>
          <td style="color:var(--text-secondary); font-size:12px;">${escapeHtml(a.detail)}</td>
        </tr>
      `).join("");
    }

    async function bookSlot(slotId) {
      if (!state.token) {
        showToast("Sign in first (e.g. click CLIENT demo button)", "warn");
        return;
      }
      const res = await fetch("/api/bookings", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ slot_id: slotId, notes: "Booked from console" }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(`${res.status}: ${data.detail}`, "err");
      } else {
        showToast(`201 Created: Booking #${data.id} (${data.status})`, "ok");
      }
      await refreshAll();
    }

    async function transitionBooking(bookingId, targetStatus) {
      const res = await fetch(`/api/bookings/${bookingId}/status`, {
        method: "PATCH",
        headers: authHeaders(),
        body: JSON.stringify({ status: targetStatus }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(`${res.status}: ${data.detail}`, "err");
        appendLabLog(`PATCH /api/bookings/${bookingId}/status -> ${targetStatus} blocked (${res.status}): ${data.detail}`, "log-err");
      } else {
        showToast(`Booking #${bookingId} -> ${data.status}`, "ok");
      }
      await refreshAll();
    }

    async function createService() {
      if (!state.token) return showToast("Sign in as ADMIN first", "warn");
      const name = document.getElementById("new-svc-name").value.trim();
      const description = document.getElementById("new-svc-desc").value.trim() || "Custom technical consultation";
      const duration_minutes = Number(document.getElementById("new-svc-duration").value);
      const price = Number(document.getElementById("new-svc-price").value);
      if (!name) return showToast("Enter a service name", "warn");

      const res = await fetch("/api/services", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ name, description, duration_minutes, price }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(`${res.status}: ${data.detail}`, "err");
      } else {
        showToast(`Created service '${data.name}'`, "ok");
        document.getElementById("new-svc-name").value = "";
      }
      await refreshAll();
    }

    async function createSlot() {
      if (!state.token) return showToast("Sign in as ADMIN or STAFF first", "warn");
      const service_id = Number(document.getElementById("new-slot-service").value);
      const capacity = Number(document.getElementById("new-slot-capacity").value);
      const rawStart = document.getElementById("new-slot-start").value;
      const start_time = rawStart ? new Date(rawStart).toISOString() : new Date(Date.now() + 3600000).toISOString();

      const res = await fetch("/api/slots", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ service_id, start_time, capacity }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(`${res.status}: ${data.detail}`, "err");
      } else {
        showToast(`Created Slot #${data.id} (cap=${data.capacity})`, "ok");
      }
      await refreshAll();
    }

    async function spawnCollisionSlot() {
      let tokenToUse = state.token;
      if (!state.user || (state.user.role !== "ADMIN" && state.user.role !== "STAFF")) {
        const loginRes = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: "staff@demo.com", password: "Staff123!" }),
        });
        const loginData = await loginRes.json();
        tokenToUse = loginData.access_token;
      }
      const svcId = state.services[0]?.id || 1;
      const start_time = new Date(Date.now() + 7200000).toISOString();
      const res = await fetch("/api/slots", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Authorization": `Bearer ${tokenToUse}` },
        body: JSON.stringify({ service_id: svcId, start_time, capacity: 1 }),
      });
      const data = await res.json();
      if (res.ok) {
        appendLabLog(`Spawned fresh 1-capacity target Slot #${data.id} (${data.service_name}).`, "log-ok");
        await fetchSlots();
        document.getElementById("collision-slot-select").value = String(data.id);
        await fetchTelemetry();
      } else {
        appendLabLog(`Failed to spawn slot (${res.status}): ${data.detail}`, "log-err");
      }
    }

    async function simulateDoubleBooking() {
      let tokenToUse = state.token;
      let actorLabel = state.user ? `${state.user.email} (${state.user.role})` : "";
      if (!tokenToUse) {
        const res = await quickLogin("client@demo.com", "Client123!");
        if (!res) return;
        tokenToUse = res.access_token;
        actorLabel = `${res.user.email} (${res.user.role})`;
      }

      let slotId = Number(document.getElementById("collision-slot-select").value);
      const targetSlot = state.slots.find(s => s.id === slotId);
      if (!targetSlot || targetSlot.status === "FULL") {
        appendLabLog("Selected slot is FULL; spawning a fresh 1-capacity slot automatically...", "log-warn");
        await spawnCollisionSlot();
        slotId = Number(document.getElementById("collision-slot-select").value);
      }

      appendLabLog(`Firing 10 parallel POST /api/bookings against Slot #${slotId} as ${actorLabel}...`, "log-info");

      const startedAt = performance.now();
      const requests = Array.from({ length: 10 }, (_, idx) =>
        fetch("/api/bookings", {
          method: "POST",
          headers: { "Content-Type": "application/json", "Authorization": `Bearer ${tokenToUse}` },
          body: JSON.stringify({ slot_id: slotId, notes: `Race thread #${idx + 1}` }),
        }).then(async r => ({ thread: idx + 1, status: r.status, body: await r.json() }))
      );

      const results = await Promise.all(requests);
      const elapsedMs = Math.round(performance.now() - startedAt);

      const winners = results.filter(r => r.status === 201);
      const conflicts = results.filter(r => r.status === 409);

      results.forEach(r => {
        if (r.status === 201) {
          appendLabLog(`Thread #${r.thread}: 201 CREATED -> Booking #${r.body.id} locked Slot #${slotId}`, "log-ok");
        } else {
          appendLabLog(`Thread #${r.thread}: ${r.status} CONFLICT -> ${r.body.detail}`, "log-err");
        }
      });

      appendLabLog(
        `Race Summary (${elapsedMs}ms): ${winners.length} Winner (201), ${conflicts.length} Blocked (409). Zero overbooking.`,
        winners.length === 1 && conflicts.length === 9 ? "log-ok" : "log-warn"
      );

      await refreshAll();
    }

    async function testRbacBoundary() {
      let clientToken = state.user?.role === "CLIENT" ? state.token : null;
      if (!clientToken) {
        const loginRes = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: "client@demo.com", password: "Client123!" }),
        });
        const loginData = await loginRes.json();
        clientToken = loginData.access_token;
      }

      appendLabLog("Sending POST /api/services using CLIENT JWT (admin-only endpoint)...", "log-info");
      const res = await fetch("/api/services", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${clientToken}`,
        },
        body: JSON.stringify({
          name: "Unauthorized Probe Service",
          description: "Should be blocked by RBAC guard",
          duration_minutes: 30,
          price: 99,
        }),
      });
      const body = await res.json();
      if (res.status === 403) {
        appendLabLog(`RBAC Guard Enforced -> 403 FORBIDDEN: ${body.detail}`, "log-ok");
        showToast("403 Forbidden verified cleanly!", "ok");
      } else {
        appendLabLog(`Unexpected response ${res.status}: ${JSON.stringify(body)}`, "log-err");
      }
    }

    async function refreshAll() {
      await Promise.all([fetchTelemetry(), fetchServices(), fetchSlots(), fetchBookings()]);
    }

    (function init() {
      const defaultStart = new Date(Date.now() + 2 * 3600000);
      defaultStart.setMinutes(0, 0, 0);
      document.getElementById("new-slot-start").value = defaultStart.toISOString().slice(0, 16);
      renderAuthPanel();
      refreshAll();
    })();
  </script>
</body>
</html>
"""

app = create_app()
