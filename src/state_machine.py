"""Finite state machine governing booking lifecycle transitions and RBAC ownership rules."""

from __future__ import annotations

from enum import Enum

from src.security import Role


class BookingStatus(str, Enum):
    """Valid lifecycle states for an appointment booking."""

    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


class InvalidStateTransitionError(Exception):
    """Raised when a booking state transition violates finite state machine rules (HTTP 409)."""


class TransitionPermissionError(Exception):
    """Raised when an actor lacks RBAC permission for a booking transition (HTTP 403)."""


ALLOWED_TRANSITIONS: dict[BookingStatus, set[BookingStatus]] = {
    BookingStatus.PENDING: {BookingStatus.CONFIRMED, BookingStatus.CANCELLED},
    BookingStatus.CONFIRMED: {BookingStatus.COMPLETED, BookingStatus.CANCELLED},
    BookingStatus.COMPLETED: set(),
    BookingStatus.CANCELLED: set(),
}


def validate_booking_transition(
    *,
    current_status: BookingStatus | str,
    target_status: BookingStatus | str,
    actor_role: Role | str,
    actor_user_id: int,
    booking_owner_id: int,
) -> tuple[BookingStatus, BookingStatus]:
    """Validate RBAC authorization and state machine legality for a booking transition.

    Returns (previous_status, next_status) if valid.
    Raises TransitionPermissionError (403) if the role/ownership check fails.
    Raises InvalidStateTransitionError (409) if the FSM transition is illegal.
    """
    prev_state = BookingStatus(current_status)
    next_state = BookingStatus(target_status)
    role = Role(actor_role)

    # 1. Enforce RBAC and ownership boundaries before inspecting state edges
    if role == Role.CLIENT:
        if booking_owner_id != actor_user_id:
            raise TransitionPermissionError("Clients can only modify their own bookings")
        if next_state != BookingStatus.CANCELLED:
            raise TransitionPermissionError(
                "Clients can only transition their own bookings to CANCELLED"
            )
    elif role not in (Role.ADMIN, Role.STAFF):
        raise TransitionPermissionError(f"Role '{role.value}' cannot transition bookings")

    # 2. Enforce strict finite state machine transitions
    allowed_targets = ALLOWED_TRANSITIONS[prev_state]
    if next_state not in allowed_targets:
        allowed_desc = ", ".join(s.value for s in sorted(allowed_targets, key=lambda s: s.value)) or "NONE (terminal state)"
        raise InvalidStateTransitionError(
            f"Invalid booking transition: {prev_state.value} -> {next_state.value}. "
            f"Allowed from {prev_state.value}: {allowed_desc}"
        )

    return prev_state, next_state


def should_release_slot_capacity(
    previous_status: BookingStatus,
    next_status: BookingStatus,
) -> bool:
    """Return True when transitioning to CANCELLED from a capacity-holding state."""
    return (
        next_status == BookingStatus.CANCELLED
        and previous_status in (BookingStatus.PENDING, BookingStatus.CONFIRMED)
    )
