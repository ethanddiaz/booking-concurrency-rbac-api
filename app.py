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
      --bg-canvas: #F8FAFC;
      --bg-card: #FFFFFF;
      --bg-subtle: #F1F5F9;
      --border: #E2E8F0;
      --border-strong: #CBD5E1;
      --text-heading: #0F172A;
      --text-body: #475569;
      --text-muted: #64748B;
      --indigo: #4F46E5;
      --indigo-hover: #4338CA;
      --indigo-soft: #EEF2FF;
      --emerald: #059669;
      --emerald-soft: #ECFDF5;
      --emerald-border: #A7F3D0;
      --amber: #D97706;
      --amber-soft: #FFFBEB;
      --amber-border: #FDE68A;
      --crimson: #DC2626;
      --crimson-soft: #FEF2F2;
      --crimson-border: #FECACA;
      --role-admin: #7C3AED;
      --role-admin-bg: #F5F3FF;
      --role-admin-border: #DDD6FE;
      --role-staff: #0D9488;
      --role-staff-bg: #F0FDFA;
      --role-staff-border: #99F6E4;
      --role-client: #2563EB;
      --role-client-bg: #EFF6FF;
      --role-client-border: #BFDBFE;
      --shadow-card: 0 4px 16px rgba(15, 23, 42, 0.05);
      --shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.06);
      --radius: 14px;
      --radius-sm: 8px;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif;
      background: var(--bg-canvas);
      color: var(--text-body);
      line-height: 1.5;
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
    }

    .tabular {
      font-variant-numeric: tabular-nums;
    }

    .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    /* Sticky Top Navigation Bar */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(255, 255, 255, 0.94);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
      box-shadow: 0 1px 8px rgba(15, 23, 42, 0.04);
    }

    .topbar-inner {
      max-width: 1440px;
      margin: 0 auto;
      padding: 12px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-icon {
      width: 38px;
      height: 38px;
      border-radius: 10px;
      background: linear-gradient(135deg, #4F46E5, #6366F1);
      color: #FFFFFF;
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
      flex-shrink: 0;
    }

    .brand h1 {
      font-size: 17px;
      font-weight: 700;
      color: var(--text-heading);
      letter-spacing: -0.02em;
    }

    .brand-sub {
      font-size: 12px;
      color: var(--text-muted);
    }

    .topbar-controls {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    .session-chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 5px 10px 5px 12px;
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 999px;
      font-size: 12px;
      color: var(--text-heading);
    }

    .role-switcher {
      display: inline-flex;
      align-items: center;
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 3px;
      gap: 3px;
    }

    .switch-btn {
      border: none;
      background: transparent;
      padding: 5px 10px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      color: var(--text-body);
      cursor: pointer;
      transition: background 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
    }

    .switch-btn:hover {
      background: #FFFFFF;
      color: var(--text-heading);
      box-shadow: var(--shadow-sm);
    }

    .switch-btn.active-admin { background: var(--role-admin); color: #FFFFFF; }
    .switch-btn.active-staff { background: var(--role-staff); color: #FFFFFF; }
    .switch-btn.active-client { background: var(--role-client); color: #FFFFFF; }

    /* Buttons */
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 8px 14px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: #FFFFFF;
      color: var(--text-heading);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      transition: transform 0.12s ease, border-color 0.15s ease, background 0.15s ease, box-shadow 0.15s ease;
    }

    .btn:hover:not(:disabled) {
      border-color: #94A3B8;
      background: #F8FAFC;
      transform: translateY(-1px);
    }

    .btn:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }

    .btn-primary {
      background: var(--indigo);
      border-color: var(--indigo);
      color: #FFFFFF;
      box-shadow: 0 2px 8px rgba(79, 70, 229, 0.22);
    }

    .btn-primary:hover:not(:disabled) {
      background: var(--indigo-hover);
      border-color: var(--indigo-hover);
    }

    .btn-emerald {
      background: var(--emerald-soft);
      border-color: var(--emerald-border);
      color: var(--emerald);
    }

    .btn-emerald:hover:not(:disabled) {
      background: #D1FAE5;
      border-color: var(--emerald);
    }

    .btn-crimson {
      background: var(--crimson-soft);
      border-color: var(--crimson-border);
      color: var(--crimson);
    }

    .btn-crimson:hover:not(:disabled) {
      background: #FEE2E2;
      border-color: var(--crimson);
    }

    .btn-sm {
      padding: 5px 10px;
      font-size: 12px;
      border-radius: 6px;
    }

    .btn-xs {
      padding: 3px 8px;
      font-size: 11px;
      border-radius: 6px;
    }

    /* Pills */
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      border: 1px solid transparent;
      white-space: nowrap;
    }

    .pill-admin { background: var(--role-admin-bg); color: var(--role-admin); border-color: var(--role-admin-border); }
    .pill-staff { background: var(--role-staff-bg); color: var(--role-staff); border-color: var(--role-staff-border); }
    .pill-client { background: var(--role-client-bg); color: var(--role-client); border-color: var(--role-client-border); }
    .pill-anon { background: var(--bg-subtle); color: var(--text-muted); border-color: var(--border); }

    .pill-open { background: var(--emerald-soft); color: var(--emerald); border-color: var(--emerald-border); }
    .pill-full { background: var(--crimson-soft); color: var(--crimson); border-color: var(--crimson-border); }
    .pill-pending { background: var(--amber-soft); color: var(--amber); border-color: var(--amber-border); }
    .pill-confirmed { background: var(--emerald-soft); color: var(--emerald); border-color: var(--emerald-border); }
    .pill-completed { background: var(--indigo-soft); color: var(--indigo); border-color: #C7D2FE; }
    .pill-cancelled { background: var(--crimson-soft); color: var(--crimson); border-color: var(--crimson-border); }

    /* Main Container */
    .page-shell {
      max-width: 1440px;
      margin: 0 auto;
      padding: 18px 24px 56px;
    }

    /* Compact Horizontal Metrics Bar */
    .metrics-strip {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 16px;
      margin-bottom: 18px;
      box-shadow: var(--shadow-sm);
    }

    .metrics-pills {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }

    .stat-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 12px;
      border-radius: 999px;
      background: var(--bg-canvas);
      border: 1px solid var(--border);
      font-size: 12px;
      color: var(--text-body);
    }

    .stat-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
    }

    .stat-pill strong {
      color: var(--text-heading);
      font-size: 13px;
      font-weight: 700;
    }

    .session-meta {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 12px;
      color: var(--text-muted);
    }

    /* Collapsible Custom Auth Drawer */
    .auth-drawer {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 18px;
      margin-bottom: 18px;
      box-shadow: var(--shadow-card);
      display: none;
    }

    .auth-drawer.open {
      display: block;
    }

    .auth-grid {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 16px;
      align-items: end;
    }

    .auth-fields {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
    }

    label.field-label {
      display: block;
      font-size: 11px;
      font-weight: 600;
      color: var(--text-muted);
      margin-bottom: 4px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    input, select {
      width: 100%;
      padding: 8px 11px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: #FFFFFF;
      color: var(--text-heading);
      font-size: 13px;
      outline: none;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }

    input:focus, select:focus {
      border-color: var(--indigo);
      box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.12);
    }

    /* 2-Column 65% / 35% SaaS Workspace */
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1.85fr) minmax(0, 1fr);
      gap: 20px;
      align-items: start;
    }

    .col-stack {
      display: flex;
      flex-direction: column;
      gap: 20px;
      min-width: 0;
    }

    .card {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
      box-shadow: var(--shadow-card);
    }

    .card-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 16px;
    }

    .card-title {
      font-size: 15px;
      font-weight: 700;
      color: var(--text-heading);
      letter-spacing: -0.01em;
    }

    .card-subtitle {
      font-size: 12px;
      color: var(--text-muted);
    }

    /* Service Filter Tabs */
    .service-tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }

    .service-tab {
      border: 1px solid var(--border);
      background: var(--bg-canvas);
      color: var(--text-body);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }

    .service-tab:hover {
      border-color: var(--indigo);
      color: var(--indigo);
    }

    .service-tab.active {
      background: var(--indigo);
      border-color: var(--indigo);
      color: #FFFFFF;
      box-shadow: 0 2px 8px rgba(79, 70, 229, 0.22);
    }

    /* Visual Time-Slot Calendar Grid */
    .slots-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(235px, 1fr));
      gap: 12px;
    }

    .slot-card {
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      background: #FFFFFF;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 12px;
      transition: transform 0.14s ease, box-shadow 0.14s ease, border-color 0.14s ease;
    }

    .slot-card:hover {
      border-color: #C7D2FE;
      box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
      transform: translateY(-1px);
    }

    .slot-card.is-full {
      background: #FAFAFA;
      border-color: var(--border);
    }

    .slot-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 8px;
    }

    .slot-id-ver {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11px;
      color: var(--text-muted);
    }

    .ver-badge {
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      color: var(--text-body);
      padding: 1px 6px;
      border-radius: 5px;
      font-weight: 600;
    }

    .slot-service {
      font-size: 14px;
      font-weight: 700;
      color: var(--text-heading);
      margin-top: 4px;
      line-height: 1.3;
    }

    .slot-time {
      font-size: 12px;
      color: var(--text-body);
      margin-top: 6px;
      display: flex;
      align-items: center;
      gap: 6px;
    }

    .slot-capacity {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .cap-label-row {
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: var(--text-muted);
      font-weight: 600;
    }

    .cap-track {
      height: 6px;
      background: var(--bg-subtle);
      border-radius: 999px;
      overflow: hidden;
    }

    .cap-fill {
      height: 100%;
      background: var(--emerald);
      border-radius: 999px;
      transition: width 0.25s ease;
    }

    .cap-fill.warn { background: var(--amber); }
    .cap-fill.full { background: var(--crimson); }

    /* Admin / Staff Management Bar */
    .manage-drawer {
      margin-top: 16px;
      padding-top: 16px;
      border-top: 1px dashed var(--border-strong);
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }

    .manage-box {
      background: var(--bg-canvas);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
    }

    .manage-box h3 {
      font-size: 12px;
      font-weight: 700;
      color: var(--text-heading);
      margin-bottom: 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .form-pair {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-bottom: 8px;
    }

    /* Bookings Lifecycle Table */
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
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      border-bottom: 1px solid var(--border);
      background: var(--bg-canvas);
      white-space: nowrap;
    }

    td {
      padding: 11px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
      color: var(--text-body);
    }

    tr:last-child td { border-bottom: none; }
    tr:hover td { background: #F8FAFC; }

    /* Right Column: Concurrency Simulator */
    .sim-controls {
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin-bottom: 14px;
    }

    .sim-row {
      display: flex;
      gap: 8px;
      align-items: center;
    }

    .thread-matrix {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 7px;
      margin-top: 12px;
    }

    .thread-tile {
      border: 1px solid var(--border);
      background: var(--bg-canvas);
      border-radius: 8px;
      padding: 7px 10px;
      font-size: 11px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-weight: 600;
    }

    .thread-tile.won {
      background: var(--emerald-soft);
      border-color: var(--emerald-border);
      color: var(--emerald);
    }

    .thread-tile.blocked {
      background: var(--crimson-soft);
      border-color: var(--crimson-border);
      color: var(--crimson);
    }

    .sim-summary {
      margin-top: 10px;
      padding: 9px 12px;
      border-radius: 8px;
      font-size: 12px;
      font-weight: 600;
      background: var(--bg-subtle);
      color: var(--text-heading);
      border: 1px solid var(--border);
    }

    .sim-summary.ok {
      background: var(--emerald-soft);
      border-color: var(--emerald-border);
      color: var(--emerald);
    }

    .rbac-result {
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 12px;
      border: 1px solid var(--border);
      background: var(--bg-canvas);
      display: none;
    }

    .rbac-result.show { display: block; }
    .rbac-result.enforced {
      background: var(--crimson-soft);
      border-color: var(--crimson-border);
      color: var(--crimson);
    }

    /* Vertical Audit Timeline */
    .timeline {
      position: relative;
      padding-left: 20px;
      max-height: 480px;
      overflow-y: auto;
    }

    .timeline::before {
      content: "";
      position: absolute;
      left: 6px;
      top: 6px;
      bottom: 6px;
      width: 2px;
      background: var(--border);
    }

    .timeline-item {
      position: relative;
      padding-bottom: 14px;
      margin-bottom: 14px;
      border-bottom: 1px solid #F1F5F9;
    }

    .timeline-item:last-child {
      margin-bottom: 0;
      padding-bottom: 0;
      border-bottom: none;
    }

    .timeline-dot {
      position: absolute;
      left: -19px;
      top: 4px;
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--indigo);
      border: 2px solid #FFFFFF;
      box-shadow: 0 0 0 1px var(--border-strong);
    }

    .timeline-dot.dot-ok { background: var(--emerald); }
    .timeline-dot.dot-err { background: var(--crimson); }
    .timeline-dot.dot-warn { background: var(--amber); }

    .timeline-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .timeline-action {
      font-size: 12px;
      font-weight: 700;
      color: var(--text-heading);
    }

    .timeline-time {
      font-size: 11px;
      color: var(--text-muted);
    }

    .timeline-detail {
      font-size: 12px;
      color: var(--text-body);
      margin-top: 3px;
    }

    .timeline-meta {
      display: flex;
      align-items: center;
      gap: 6px;
      margin-top: 5px;
      font-size: 11px;
      color: var(--text-muted);
      flex-wrap: wrap;
    }

    .toast {
      position: fixed;
      right: 22px;
      bottom: 22px;
      background: #0F172A;
      color: #F8FAFC;
      border-radius: 10px;
      padding: 11px 16px;
      font-size: 13px;
      font-weight: 500;
      box-shadow: 0 12px 30px rgba(15, 23, 42, 0.25);
      z-index: 60;
      display: none;
      max-width: 400px;
      border-left: 4px solid var(--indigo);
    }

    @media (max-width: 1080px) {
      .workspace { grid-template-columns: 1fr; }
      .manage-drawer { grid-template-columns: 1fr; }
      .auth-grid { grid-template-columns: 1fr; }
      .auth-fields { grid-template-columns: 1fr; }
    }

    @media (max-width: 640px) {
      .topbar-inner { padding: 12px 14px; }
      .page-shell { padding: 14px 14px 48px; }
      .thread-matrix { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <!-- Top Sticky Navigation Bar -->
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <div class="brand-icon" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="4" width="18" height="18" rx="2" ry="2"></rect>
            <line x1="16" y1="2" x2="16" y2="6"></line>
            <line x1="8" y1="2" x2="8" y2="6"></line>
            <line x1="3" y1="10" x2="21" y2="10"></line>
            <path d="M9 16l2 2 4-4"></path>
          </svg>
        </div>
        <div>
          <h1>Booking, RBAC &amp; Concurrency Control Console</h1>
          <div class="brand-sub">HS256 JWT Auth · Optimistic Version CAS · Finite State Machine</div>
        </div>
      </div>

      <div class="topbar-controls">
        <div class="session-chip">
          <span id="active-user-label">Not signed in</span>
          <span class="pill pill-anon" id="active-role-pill">ANONYMOUS</span>
        </div>

        <div class="role-switcher" role="group" aria-label="One-click role switcher">
          <button class="switch-btn" id="sw-admin" onclick="quickLogin('admin@demo.com', 'Admin123!')">Switch to Admin</button>
          <button class="switch-btn" id="sw-staff" onclick="quickLogin('staff@demo.com', 'Staff123!')">Switch to Staff</button>
          <button class="switch-btn" id="sw-client" onclick="quickLogin('client@demo.com', 'Client123!')">Switch to Client</button>
        </div>

        <button class="btn btn-sm" onclick="toggleAuthDrawer()">Custom Auth</button>
        <button class="btn btn-sm" onclick="logout()" id="signout-btn" style="display:none;">Sign Out</button>
        <a class="btn btn-sm btn-primary" href="/docs" target="_blank" rel="noopener">Swagger /docs</a>
      </div>
    </div>
  </header>

  <main class="page-shell">
    <!-- Compact Horizontal Metrics Bar -->
    <section class="metrics-strip" aria-label="Live System Telemetry">
      <div class="metrics-pills">
        <div class="stat-pill">
          <span class="stat-dot" style="background: var(--emerald);"></span>
          <span>Open Slots</span>
          <strong class="tabular" id="kpi-open-slots">-</strong>
          <span style="color:var(--text-muted);" id="kpi-full-slots">(- full)</span>
        </div>
        <div class="stat-pill">
          <span class="stat-dot" style="background: var(--indigo);"></span>
          <span>Active Bookings</span>
          <strong class="tabular" id="kpi-active-bookings">-</strong>
          <span style="color:var(--text-muted);" id="kpi-confirmed-bookings">(- confirmed)</span>
        </div>
        <div class="stat-pill">
          <span class="stat-dot" style="background: var(--crimson);"></span>
          <span>Blocked 409 Collisions</span>
          <strong class="tabular" id="kpi-conflicts" style="color:var(--crimson);">-</strong>
        </div>
        <div class="stat-pill">
          <span class="stat-dot" style="background: var(--amber);"></span>
          <span>Audit Logs</span>
          <strong class="tabular" id="kpi-audit-events">-</strong>
        </div>
      </div>

      <div class="session-meta">
        <span class="mono" id="jwt-preview" style="font-size:11px;">JWT: Anonymous</span>
        <button class="btn btn-xs" onclick="refreshAll()">Refresh</button>
      </div>
    </section>

    <!-- Optional Custom Login / Register Drawer -->
    <section class="auth-drawer" id="auth-drawer" aria-label="Custom Authentication">
      <div class="auth-grid">
        <div class="auth-fields">
          <div>
            <label class="field-label" for="custom-email">Email</label>
            <input type="email" id="custom-email" placeholder="user@example.com" />
          </div>
          <div>
            <label class="field-label" for="custom-password">Password</label>
            <input type="password" id="custom-password" placeholder="Min 6 characters" />
          </div>
          <div>
            <label class="field-label" for="custom-name">Full Name (Registration)</label>
            <input type="text" id="custom-name" placeholder="Aria Chen" />
          </div>
        </div>
        <div style="display:flex; gap:8px;">
          <button class="btn btn-primary" onclick="customLogin()">Sign In</button>
          <button class="btn btn-emerald" onclick="customRegister()">Register Client</button>
        </div>
      </div>
      <div style="margin-top:8px; font-size:12px; color:var(--text-muted);" id="role-permissions-text">
        Permissions: Browse public services &amp; open time slots.
      </div>
    </section>

    <!-- 2-Column Workspace: Left 65% / Right 35% -->
    <div class="workspace">
      <!-- LEFT COLUMN (65%): Visual Time-Slot Calendar Grid & Bookings Board -->
      <div class="col-stack">
        <section class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Time-Slot Calendar &amp; Capacity Availability</div>
              <div class="card-subtitle">Filter by service, inspect optimistic lock versions, and book open slots atomically</div>
            </div>
            <span class="pill pill-open" id="calendar-count-pill">0 slots</span>
          </div>

          <div class="service-tabs" id="service-tabs" role="tablist" aria-label="Filter slots by service"></div>

          <div class="slots-grid" id="slots-grid"></div>

          <!-- Admin / Staff Inline Provisioning -->
          <div class="manage-drawer">
            <div class="manage-box">
              <h3>
                <span>Create Service</span>
                <span class="pill pill-admin">ADMIN only</span>
              </h3>
              <div class="form-pair">
                <input type="text" id="new-svc-name" placeholder="Service name" />
                <input type="number" id="new-svc-duration" placeholder="Min" value="45" min="5" />
              </div>
              <div class="form-pair" style="margin-bottom:0;">
                <input type="text" id="new-svc-desc" placeholder="Short description" />
                <div style="display:flex; gap:6px;">
                  <input type="number" id="new-svc-price" placeholder="Price" value="150" step="10" />
                  <button class="btn btn-sm btn-primary" onclick="createService()">Create</button>
                </div>
              </div>
            </div>

            <div class="manage-box">
              <h3>
                <span>Create Time Slot</span>
                <span class="pill pill-staff">ADMIN / STAFF</span>
              </h3>
              <div class="form-pair">
                <select id="new-slot-service"></select>
                <input type="number" id="new-slot-capacity" placeholder="Capacity" value="1" min="1" />
              </div>
              <div class="form-pair" style="margin-bottom:0;">
                <input type="datetime-local" id="new-slot-start" />
                <button class="btn btn-sm btn-primary" onclick="createSlot()">Add Slot</button>
              </div>
            </div>
          </div>
        </section>

        <!-- Bookings Lifecycle Table -->
        <section class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Bookings Lifecycle Board</div>
              <div class="card-subtitle">Strict FSM: PENDING &rarr; CONFIRMED &rarr; COMPLETED | CANCELLED (releases slot capacity)</div>
            </div>
            <span class="pill pill-anon" id="bookings-scope-pill">Sign in to inspect</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Booking</th>
                  <th>Service</th>
                  <th>Client</th>
                  <th>Slot</th>
                  <th>State</th>
                  <th>Lifecycle Actions</th>
                </tr>
              </thead>
              <tbody id="bookings-tbody"></tbody>
            </table>
          </div>
        </section>
      </div>

      <!-- RIGHT COLUMN (35%): Concurrency Simulator & Live Audit Timeline -->
      <aside class="col-stack">
        <!-- Concurrency Collision Simulator -->
        <section class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Concurrency &amp; RBAC Sandbox</div>
              <div class="card-subtitle">Verify atomic CAS race defense &amp; 403 boundary checks</div>
            </div>
            <span class="pill pill-completed">Live Test</span>
          </div>

          <div class="sim-controls">
            <div class="sim-row">
              <select id="collision-slot-select" aria-label="Target slot for race simulation"></select>
              <button class="btn btn-sm" onclick="spawnCollisionSlot()" title="Create a fresh 1-capacity slot">+ 1-Cap</button>
            </div>
            <button class="btn btn-primary" onclick="simulateDoubleBooking()">
              Run 10-Thread Booking Race
            </button>
            <button class="btn btn-crimson" onclick="testRbacBoundary()">
              Test RBAC 403 Guard (Client &rarr; POST /api/services)
            </button>
          </div>

          <div class="sim-summary tabular" id="sim-summary">
            Ready to dispatch 10 parallel <span class="mono">POST /api/bookings</span> requests via <span class="mono">Promise.all()</span>.
          </div>

          <div class="thread-matrix" id="thread-matrix"></div>

          <div class="rbac-result" id="rbac-result"></div>
        </section>

        <!-- Vertical Audit Timeline -->
        <section class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Live Audit Timeline</div>
              <div class="card-subtitle">Immutable log of state transitions &amp; blocked 409 collisions</div>
            </div>
          </div>
          <div class="timeline" id="audit-timeline"></div>
        </section>
      </aside>
    </div>
  </main>

  <div class="toast" id="toast"></div>

  <script>
    const state = {
      token: localStorage.getItem("booking_jwt") || null,
      user: JSON.parse(localStorage.getItem("booking_user") || "null"),
      services: [],
      slots: [],
      bookings: [],
      telemetry: null,
      selectedServiceId: "ALL",
    };

    const ROLE_PERMISSIONS = {
      ADMIN: "Permissions: Manage services & slots, view all bookings, inspect audit logs, transition any state.",
      STAFF: "Permissions: Create time slots, view all bookings, confirm/complete/cancel bookings.",
      CLIENT: "Permissions: Browse services & slots, book open slots, view & cancel own bookings.",
    };

    function showToast(message, tone = "info") {
      const el = document.getElementById("toast");
      const colors = { ok: "#059669", err: "#DC2626", warn: "#D97706", info: "#4F46E5" };
      el.style.borderLeftColor = colors[tone] || colors.info;
      el.textContent = message;
      el.style.display = "block";
      clearTimeout(showToast._timer);
      showToast._timer = setTimeout(() => { el.style.display = "none"; }, 4000);
    }

    function toggleAuthDrawer() {
      document.getElementById("auth-drawer").classList.toggle("open");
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

    function formatUtcWindow(startIso, endIso) {
      const s = new Date(startIso);
      const e = new Date(endIso);
      if (Number.isNaN(s.getTime())) return escapeHtml(startIso);
      const dateStr = s.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
      const sTime = s.toISOString().slice(11, 16);
      const eTime = Number.isNaN(e.getTime()) ? "" : e.toISOString().slice(11, 16);
      return `${dateStr} · ${sTime}${eTime ? "–" + eTime : ""} UTC`;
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
      const signoutBtn = document.getElementById("signout-btn");
      const scopePill = document.getElementById("bookings-scope-pill");

      ["sw-admin", "sw-staff", "sw-client"].forEach(id => {
        document.getElementById(id).className = "switch-btn";
      });

      if (!state.user || !state.token) {
        pill.className = "pill pill-anon";
        pill.textContent = "ANONYMOUS";
        label.textContent = "Not signed in";
        preview.textContent = "JWT: Anonymous";
        perms.textContent = "Permissions: Browse public services & open time slots.";
        signoutBtn.style.display = "none";
        scopePill.className = "pill pill-anon";
        scopePill.textContent = "Sign in to inspect";
        return;
      }

      const role = state.user.role;
      pill.className = "pill " + (role === "ADMIN" ? "pill-admin" : role === "STAFF" ? "pill-staff" : "pill-client");
      pill.textContent = role;
      label.textContent = state.user.email;
      preview.textContent = `JWT: ${state.token.slice(0, 22)}...${state.token.slice(-10)}`;
      perms.textContent = ROLE_PERMISSIONS[role] || "";
      signoutBtn.style.display = "inline-flex";

      if (role === "ADMIN") document.getElementById("sw-admin").classList.add("active-admin");
      if (role === "STAFF") document.getElementById("sw-staff").classList.add("active-staff");
      if (role === "CLIENT") document.getElementById("sw-client").classList.add("active-client");

      scopePill.className = "pill " + (role === "CLIENT" ? "pill-client" : "pill-completed");
      scopePill.textContent = role === "CLIENT" ? "My Bookings Only" : "All Bookings (Org)";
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
      showToast(`Active session: ${data.user.role} (${data.user.email})`, "ok");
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
      showToast(`Registered CLIENT ${data.email}. Signing in...`, "ok");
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
      document.getElementById("kpi-full-slots").textContent = `(${t.full_slots} full)`;
      document.getElementById("kpi-active-bookings").textContent = t.active_bookings;
      document.getElementById("kpi-confirmed-bookings").textContent = `(${t.confirmed_bookings} confirmed)`;
      document.getElementById("kpi-conflicts").textContent = t.blocked_conflicts_409;
      document.getElementById("kpi-audit-events").textContent = t.total_audit_events;
      renderAuditTimeline(t.recent_audit_logs || []);
    }

    async function fetchServices() {
      const res = await fetch(`/api/services?_t=${Date.now()}`);
      if (!res.ok) return;
      state.services = await res.json();
      const select = document.getElementById("new-slot-service");
      select.innerHTML = state.services
        .map(s => `<option value="${s.id}">${escapeHtml(s.name)} (${s.duration_minutes}m · $${s.price})</option>`)
        .join("");
      renderServiceTabs();
    }

    function renderServiceTabs() {
      const container = document.getElementById("service-tabs");
      const allBtn = `<button class="service-tab ${state.selectedServiceId === "ALL" ? "active" : ""}" onclick="selectServiceFilter('ALL')">All Services (${state.slots.length})</button>`;
      const tabs = state.services.map(svc => {
        const count = state.slots.filter(sl => sl.service_id === svc.id).length;
        const active = String(state.selectedServiceId) === String(svc.id) ? "active" : "";
        return `<button class="service-tab ${active}" onclick="selectServiceFilter(${svc.id})">${escapeHtml(svc.name)} · $${svc.price} (${count})</button>`;
      }).join("");
      container.innerHTML = allBtn + tabs;
    }

    function selectServiceFilter(svcId) {
      state.selectedServiceId = svcId;
      renderServiceTabs();
      renderSlotsGrid();
    }

    async function fetchSlots() {
      const res = await fetch(`/api/slots?_t=${Date.now()}`);
      if (!res.ok) return;
      state.slots = await res.json();
      renderServiceTabs();
      renderSlotsGrid();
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
      const ordered = [
        ...openSlots.filter(s => s.available_spots === 1),
        ...openSlots.filter(s => s.available_spots !== 1),
        ...state.slots.filter(s => s.status === "FULL"),
      ];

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

    function renderSlotsGrid() {
      const grid = document.getElementById("slots-grid");
      const filtered = state.selectedServiceId === "ALL"
        ? state.slots
        : state.slots.filter(s => String(s.service_id) === String(state.selectedServiceId));

      document.getElementById("calendar-count-pill").textContent = `${filtered.length} slot${filtered.length === 1 ? "" : "s"}`;

      if (filtered.length === 0) {
        grid.innerHTML = `<div style="grid-column:1/-1; padding:20px; text-align:center; color:var(--text-muted); font-size:13px;">No time slots for this service filter yet.</div>`;
        return;
      }

      grid.innerHTML = filtered.map(s => {
        const pct = Math.min(100, Math.round((s.booked_count / s.capacity) * 100));
        const isFull = s.status === "FULL";
        const fillClass = isFull ? "full" : (pct > 0 ? "warn" : "");
        return `
          <article class="slot-card ${isFull ? "is-full" : ""}">
            <div>
              <div class="slot-top">
                <div class="slot-id-ver mono">
                  <span>Slot #${s.id}</span>
                  <span class="ver-badge">v${s.version}</span>
                </div>
                <span class="pill ${isFull ? "pill-full" : "pill-open"}">${s.status}</span>
              </div>
              <div class="slot-service">${escapeHtml(s.service_name)}</div>
              <div class="slot-time tabular">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <circle cx="12" cy="12" r="10"></circle>
                  <polyline points="12 6 12 12 16 14"></polyline>
                </svg>
                <span>${formatUtcWindow(s.start_time, s.end_time)}</span>
              </div>
            </div>

            <div class="slot-capacity">
              <div class="cap-label-row tabular">
                <span>Capacity</span>
                <span>${s.booked_count}/${s.capacity} spots (${s.available_spots} left)</span>
              </div>
              <div class="cap-track">
                <div class="cap-fill ${fillClass}" style="width:${pct}%"></div>
              </div>
              <button class="btn btn-sm ${isFull ? "" : "btn-primary"}" style="margin-top:6px; width:100%;" ${isFull ? "disabled" : ""} onclick="bookSlot(${s.id})">
                ${isFull ? "Slot Full" : "Book Slot"}
              </button>
            </div>
          </article>
        `;
      }).join("");
    }

    function renderBookings() {
      const tbody = document.getElementById("bookings-tbody");
      if (!state.token) {
        tbody.innerHTML = `<tr><td colspan="6" style="color:var(--text-muted); text-align:center; padding:18px;">Use the role switcher above to sign in as Admin, Staff, or Client and manage bookings.</td></tr>`;
        return;
      }
      if (state.bookings.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" style="color:var(--text-muted); text-align:center; padding:18px;">No bookings recorded yet for the active scope.</td></tr>`;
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
            <td class="mono tabular" style="font-weight:700; color:var(--text-heading);">#${b.id}</td>
            <td style="font-weight:600; color:var(--text-heading);">${escapeHtml(b.service_name)}</td>
            <td>${escapeHtml(b.user_email)}</td>
            <td class="mono tabular">Slot #${b.slot_id}</td>
            <td><span class="pill ${stClass}">${st}</span></td>
            <td style="display:flex; gap:6px; flex-wrap:wrap;">
              ${canConfirmComplete ? `<button class="btn btn-xs btn-emerald" ${st !== "PENDING" ? "disabled" : ""} onclick="transitionBooking(${b.id}, 'CONFIRMED')">Confirm</button>` : ""}
              ${canConfirmComplete ? `<button class="btn btn-xs btn-primary" ${st !== "CONFIRMED" ? "disabled" : ""} onclick="transitionBooking(${b.id}, 'COMPLETED')">Complete</button>` : ""}
              <button class="btn btn-xs btn-crimson" ${isTerminal ? "disabled" : ""} onclick="transitionBooking(${b.id}, 'CANCELLED')">Cancel</button>
              ${st === "CANCELLED" ? `<button class="btn btn-xs" title="Verify FSM rejects CANCELLED -> CONFIRMED with 409" onclick="transitionBooking(${b.id}, 'CONFIRMED')">Test 409</button>` : ""}
            </td>
          </tr>
        `;
      }).join("");
    }

    function renderAuditTimeline(logs) {
      const container = document.getElementById("audit-timeline");
      if (logs.length === 0) {
        container.innerHTML = `<div style="font-size:12px; color:var(--text-muted);">No audit events recorded yet.</div>`;
        return;
      }
      container.innerHTML = logs.map(a => {
        const dotClass = a.action === "CONCURRENCY_CONFLICT_BLOCKED"
          ? "dot-err"
          : a.action === "BOOKING_CREATED" || a.action === "SLOT_CREATED"
          ? "dot-ok"
          : a.action === "SYSTEM_SEEDED"
          ? "dot-warn"
          : "";
        const rolePillClass = a.role === "ADMIN" ? "pill-admin" : a.role === "STAFF" ? "pill-staff" : "pill-client";
        const transitionText = a.previous_state
          ? `${escapeHtml(a.previous_state)} → ${escapeHtml(a.new_state || "-")}`
          : (a.new_state ? escapeHtml(a.new_state) : "");
        return `
          <div class="timeline-item">
            <span class="timeline-dot ${dotClass}"></span>
            <div class="timeline-head">
              <span class="timeline-action">${escapeHtml(a.action)}</span>
              <span class="timeline-time mono tabular">${escapeHtml(a.timestamp.replace("T", " ").replace("+00:00", "Z"))}</span>
            </div>
            <div class="timeline-detail">${escapeHtml(a.detail)}</div>
            <div class="timeline-meta">
              <span class="pill ${rolePillClass}">${escapeHtml(a.role)}</span>
              <span>${escapeHtml(a.actor_email)}</span>
              ${transitionText ? `<span class="mono" style="color:var(--text-heading); font-weight:600;">${transitionText}</span>` : ""}
            </div>
          </div>
        `;
      }).join("");
    }

    async function bookSlot(slotId) {
      if (!state.token) {
        showToast("Switch to Client (or any role) above to book a slot", "warn");
        return;
      }
      const res = await fetch("/api/bookings", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ slot_id: slotId, notes: "Booked from SaaS console" }),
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
      } else {
        showToast(`Booking #${bookingId} transitioned to ${data.status}`, "ok");
      }
      await refreshAll();
    }

    async function createService() {
      if (!state.token) return showToast("Switch to ADMIN first", "warn");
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
      if (!state.token) return showToast("Switch to ADMIN or STAFF first", "warn");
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
        showToast(`Created Slot #${data.id} (capacity=${data.capacity})`, "ok");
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
        showToast(`Spawned 1-capacity Slot #${data.id}`, "ok");
        await fetchSlots();
        document.getElementById("collision-slot-select").value = String(data.id);
        await fetchTelemetry();
      } else {
        showToast(`Failed to spawn slot (${res.status}): ${data.detail}`, "err");
      }
    }

    async function simulateDoubleBooking() {
      let tokenToUse = state.token;
      if (!tokenToUse) {
        const res = await quickLogin("client@demo.com", "Client123!");
        if (!res) return;
        tokenToUse = res.access_token;
      }

      let slotId = Number(document.getElementById("collision-slot-select").value);
      const targetSlot = state.slots.find(s => s.id === slotId);
      if (!targetSlot || targetSlot.status === "FULL") {
        await spawnCollisionSlot();
        slotId = Number(document.getElementById("collision-slot-select").value);
      }

      const matrix = document.getElementById("thread-matrix");
      const summary = document.getElementById("sim-summary");
      summary.className = "sim-summary tabular";
      summary.textContent = `Dispatching 10 parallel requests to Slot #${slotId}...`;
      matrix.innerHTML = Array.from({ length: 10 }, (_, idx) => `
        <div class="thread-tile tabular">
          <span>Thread #${idx + 1}</span>
          <span>RUNNING...</span>
        </div>
      `).join("");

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

      matrix.innerHTML = results.map(r => {
        if (r.status === 201) {
          return `<div class="thread-tile won tabular"><span>Thread #${r.thread}</span><span>201 WON (#${r.body.id})</span></div>`;
        }
        return `<div class="thread-tile blocked tabular"><span>Thread #${r.thread}</span><span>${r.status} BLOCKED</span></div>`;
      }).join("");

      summary.className = winners.length === 1 && conflicts.length === 9 ? "sim-summary ok tabular" : "sim-summary tabular";
      summary.textContent = `Slot #${slotId} Race (${elapsedMs}ms): ${winners.length} Winner (201) · ${conflicts.length} Blocked (409)`;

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
      const box = document.getElementById("rbac-result");
      box.className = res.status === 403 ? "rbac-result show enforced" : "rbac-result show";
      box.innerHTML = `<strong>HTTP ${res.status}</strong> · <span class="mono">POST /api/services</span> as <span class="pill pill-client">CLIENT</span><br/>${escapeHtml(body.detail || JSON.stringify(body))}`;
      if (res.status === 403) {
        showToast("RBAC 403 Forbidden guard verified!", "ok");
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
