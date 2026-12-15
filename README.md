# Booking, RBAC & Concurrency Control API

[![CI Pipeline](https://img.shields.io/badge/CI-pytest%20%2B%20FastAPI%20Smoke-10B981?style=flat-square)](#)
[![Python 3.11.11](https://img.shields.io/badge/Python-3.11.11-38BDF8?style=flat-square)](#)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render%20Ready-F2C811?style=flat-square)](#render-manual-deployment-guide)

A production-grade **Appointment & Resource Booking Backend** built with **FastAPI**, **PyJWT (HS256)**, and **SQLite WAL**, demonstrating strict Role-Based Access Control (RBAC), deterministic Finite State Machine (FSM) transitions, and multi-threaded **double-booking prevention** via `threading.RLock`, `BEGIN IMMEDIATE` transactions, and optimistic version Compare-And-Swap (CAS).

---

## Architecture & Concurrency Flow

```text
  +--------------------+        JWT Bearer (HS256)         +----------------------------+
  |  Dark Mode UI (/)  | --------------------------------> |     FastAPI App (app.py)   |
  |  10-Thread Race    |   Cache-Control: no-store         |  Pydantic v2 + OpenAPI     |
  +--------------------+                                   +-------------+--------------+
                                                                         |
                                                                         v
  +--------------------+      RBAC Guard (401/403)         +----------------------------+
  |  src/security.py   | <-------------------------------- |     src/service.py         |
  |  PBKDF2 + PyJWT    |                                   |  Domain Logic & Seeding    |
  +--------------------+                                   +------+--------------+------+
                                                                  |              |
                                           FSM Validation (409)   |              |  Atomic CAS
                                                                  v              v
  +--------------------+                                   +----------------------------+
  | src/state_machine  |                                   |      src/database.py       |
  | PENDING->CONFIRMED |                                   |  RLock + BEGIN IMMEDIATE   |
  | ->COMPLETED/CANCEL |                                   |  SQLite WAL + audit_logs   |
  +--------------------+                                   +----------------------------+
```

---

## Role-Based Access Control (RBAC) Matrix

| Capability / Endpoint | `ADMIN` | `STAFF` | `CLIENT` | Unauthenticated |
| :--- | :---: | :---: | :---: | :---: |
| Browse Services & Time Slots (`GET`) | ✅ | ✅ | ✅ | ✅ |
| View Live Telemetry & Audit Trail (`GET /api/telemetry`) | ✅ | ✅ | ✅ | ✅ |
| Create Bookable Services (`POST /api/services`) | ✅ | ❌ (`403`) | ❌ (`403`) | ❌ (`401`) |
| Create Time Slots (`POST /api/slots`) | ✅ | ✅ | ❌ (`403`) | ❌ (`401`) |
| Book an Open Slot (`POST /api/bookings`) | ✅ | ✅ | ✅ | ❌ (`401`) |
| List Bookings (`GET /api/bookings`) | All | All | Own Only | ❌ (`401`) |
| Confirm / Complete Booking (`PATCH .../status`) | ✅ | ✅ | ❌ (`403`) | ❌ (`401`) |
| Cancel Booking (`PATCH .../status`) | Any | Any | Own Only | ❌ (`401`) |

### Seeded Demo Credentials
- **Admin:** `admin@demo.com` / `Admin123!` (`ADMIN`)
- **Staff:** `staff@demo.com` / `Staff123!` (`STAFF`)
- **Client:** `client@demo.com` / `Client123!` (`CLIENT`)

---

## Core Engineering Patterns

### 1. Double-Booking Prevention (RLock + `BEGIN IMMEDIATE` + Optimistic Version CAS)
To guarantee that two concurrent clients never reserve the last spot of a `capacity = 1` slot:
1. **Application Lock (`threading.RLock`)**: Serializes critical write sections across worker threads in the Python process.
2. **Database Write Lock (`BEGIN IMMEDIATE`)**: Acquires SQLite's reserved write lock upfront at transaction start, preventing read-to-write upgrade deadlocks.
3. **Optimistic Compare-And-Swap (`version` + capacity guard)**:
   ```sql
   UPDATE time_slots
   SET booked_count = booked_count + 1,
       version = version + 1
   WHERE id = ? AND version = ? AND booked_count < capacity
   ```
   If `rowcount != 1`, the service rolls back, increments the `blocked_conflicts_409` telemetry counter, records a `CONCURRENCY_CONFLICT_BLOCKED` audit entry, and deterministically returns **`409 Conflict`**.

### 2. Finite State Machine (`src/state_machine.py`)
Bookings strictly enforce valid lifecycle edges:
- `PENDING` -> `CONFIRMED` or `CANCELLED`
- `CONFIRMED` -> `COMPLETED` or `CANCELLED`
- `COMPLETED` -> *(Terminal state — any transition returns `409 Conflict`)*
- `CANCELLED` -> *(Terminal state — any transition returns `409 Conflict`)*

Transitioning a booking from `PENDING` or `CONFIRMED` to `CANCELLED` atomically decrements `booked_count` and bumps the slot `version`, immediately restoring availability.

---

## REST API Reference

| Method | Path | Auth / Role | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Public | Self-contained Dark Mode interactive console |
| `POST` | `/api/auth/register` | Public | Register a new `CLIENT` (`201` / `409`) |
| `POST` | `/api/auth/login` | Public | Authenticate & receive HS256 JWT (`200` / `401`) |
| `GET` | `/api/services` | Public | List all bookable services |
| `POST` | `/api/services` | `ADMIN` | Create a new service (`201` / `403`) |
| `GET` | `/api/slots` | Public | List slots with `capacity`, `booked_count`, `version`, `OPEN`/`FULL` |
| `POST` | `/api/slots` | `ADMIN`, `STAFF` | Create a new time slot (`201` / `403`) |
| `POST` | `/api/bookings` | Authenticated | Atomically reserve a slot (`201` / `409`) |
| `GET` | `/api/bookings` | Authenticated | List all (`ADMIN`/`STAFF`) or own (`CLIENT`) bookings |
| `PATCH` | `/api/bookings/{id}/status` | Authenticated | Transition state (`CONFIRMED`, `COMPLETED`, `CANCELLED`) |
| `GET` | `/api/telemetry` | Public | Live KPI metrics, `409` conflict counter, & audit logs |

---

## Local Setup & Verification

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full test suite (including 10-thread concurrency collision test)
pytest -v

# 4. Launch the API and interactive Dark Mode console
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` for the interactive console or `http://127.0.0.1:8000/docs` for Swagger UI with `BearerAuth`.

---

## Render Manual Deployment Guide

Deploy for `$0/month` on Render as a **Web Service** (no `render.yaml` required):

- **Runtime:** Python 3 (pinned automatically via `.python-version` to `3.11.11`)
- **Build Command:**
  ```bash
  pip install -r requirements.txt
  ```
- **Start Command:**
  ```bash
  uvicorn app:app --host 0.0.0.0 --port $PORT
  ```
- **Optional Environment Variables:**
  - `JWT_SECRET`: Strong random secret string for signing HS256 JWTs in production.
  - `JWT_EXPIRE_MINUTES`: Token TTL in minutes (default: `480`).
