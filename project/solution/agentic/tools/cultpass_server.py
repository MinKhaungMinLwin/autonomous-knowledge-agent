"""MCP server with the CultPass support tools. It is the only code that touches cultpass.db.

Run on its own with `python -m agentic.tools.cultpass_server` from the solution folder.
Every tool returns {"ok": bool, "data": ..., "error": {"code", "message"} | None}.
"""
import calendar
import functools
import logging
import unicodedata
import uuid
from datetime import datetime, timedelta
from typing import Literal

from fastmcp import FastMCP
from sqlalchemy import create_engine, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from agentic import config
from data.models.cultpass import Experience, RefundRequest, Reservation, Subscription, User

mcp = FastMCP("cultpass")
log = logging.getLogger(__name__)

READ = {"readOnlyHint": True}
WRITE = {"readOnlyHint": False}
FREE_CANCELLATION = timedelta(hours=24)
# A late cancellation still uses up one experience, so it keeps its own status.
COUNTS_TOWARDS_QUOTA = ("reserved", "attended", "cancelled_late")


class ToolError(Exception):
    """An expected problem, reported to the caller as a structured error."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def db_tool(function):
    """Give the tool a database session, commit on success, and return the common response format.

    With check_only, the tool runs fully and is then rolled back. The caller learns whether a change is
    possible and what its result would be, without anything being saved.
    """

    @functools.wraps(function)
    def wrapper(*args, check_only: bool = False):
        try:
            if not config.CULTPASS_DB.exists():
                raise ToolError("DATABASE_ERROR", "cultpass.db was not found. Run 01_external_db_setup.ipynb.")
            engine = create_engine(f"sqlite:///{config.CULTPASS_DB}")
            try:
                with Session(engine) as session:
                    data = function(session, *args)
                    session.rollback() if check_only else session.commit()
            finally:
                engine.dispose()
            return {"ok": True, "data": data, "error": None}
        except ToolError as error:
            return {"ok": False, "data": None, "error": {"code": error.code, "message": str(error)}}
        except SQLAlchemyError:
            log.exception("Database error in %s", function.__name__)
            return {"ok": False, "data": None,
                    "error": {"code": "DATABASE_ERROR", "message": "The customer database is unavailable."}}

    return wrapper


# --- helpers ---------------------------------------------------------------

def find_user(session: Session, user_id: str) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise ToolError("NOT_FOUND", "No customer has this ID.")
    return user


def find_active_user(session: Session, user_id: str) -> User:
    user = find_user(session, user_id)
    if user.is_blocked:
        raise ToolError("ACCOUNT_BLOCKED", "This account is blocked and needs a review by human support.")
    return user


def find_subscription(user: User) -> Subscription:
    if user.subscription is None:
        raise ToolError("NO_SUBSCRIPTION", "This customer has no subscription.")
    return user.subscription


def find_reservation(session: Session, user_id: str, reservation_id: str) -> Reservation:
    reservation = session.get(Reservation, reservation_id)
    # The same error for "missing" and "someone else's", so nothing leaks about other customers.
    if reservation is None or reservation.user_id != user_id:
        raise ToolError("NOT_FOUND", "This customer has no reservation with this ID.")
    return reservation


def quota_used(user: User, month: datetime) -> int:
    return sum(
        r.status in COUNTS_TOWARDS_QUOTA
        and (r.experience.when.year, r.experience.when.month) == (month.year, month.month)
        for r in user.reservations
    )


def covers(subscription: Subscription | None, moment: datetime) -> bool:
    """A cancelled subscription can still be used until its end date."""
    if subscription is None:
        return False
    return subscription.status == "active" or bool(
        subscription.status == "cancelled" and subscription.ended_at and moment < subscription.ended_at
    )


def next_billing_date(started_at: datetime, now: datetime) -> datetime:
    """The next monthly anniversary of the start date, clamped for short months."""
    year, month = now.year, now.month
    while True:
        day = min(started_at.day, calendar.monthrange(year, month)[1])
        candidate = started_at.replace(year=year, month=month, day=day)
        if candidate > now:
            return candidate
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def normalise(text: str) -> str:
    """Lower case without accents, so that "Sao Paulo" matches "São Paulo"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def experience_view(experience: Experience) -> dict:
    return {
        "experience_id": experience.experience_id,
        "title": experience.title,
        "description": experience.description,
        "location": experience.location,
        "when": experience.when.isoformat(timespec="minutes"),
        "slots_available": experience.slots_available,
        "sold_out": experience.slots_available <= 0,
        "is_premium": experience.is_premium,
    }


def reservation_view(reservation: Reservation) -> dict:
    return {
        "reservation_id": reservation.reservation_id,
        "status": reservation.status,
        "title": reservation.experience.title,
        "location": reservation.experience.location,
        "when": reservation.experience.when.isoformat(timespec="minutes"),
    }


# --- read tools ------------------------------------------------------------

@mcp.tool(annotations=READ)
def get_customer_profile(user_id: str) -> dict:
    """Get the customer's account status, subscription, and experiences left this month."""
    return _get_customer_profile(user_id)


@db_tool
def _get_customer_profile(session: Session, user_id: str) -> dict:
    user = find_user(session, user_id)
    profile = {
        "user_id": user.user_id, "name": user.full_name, "is_blocked": user.is_blocked,
        "can_book_events": not user.is_blocked and covers(user.subscription, datetime.now()),
        "subscription": None,
    }
    if subscription := user.subscription:
        used = quota_used(user, datetime.now())
        profile["subscription"] = {
            "status": subscription.status,
            "tier": subscription.tier,
            "started_on": subscription.started_at.date().isoformat(),
            "ends_on": subscription.ended_at.date().isoformat() if subscription.ended_at else None,
            "monthly_quota": subscription.monthly_quota,
            "used_this_month": used,
            "remaining_this_month": max(subscription.monthly_quota - used, 0),
        }
    return profile


@mcp.tool(annotations=READ)
def list_reservations(user_id: str, include_past: bool = False) -> dict:
    """List the customer's upcoming reservations. Set include_past to also get past and cancelled ones."""
    return _list_reservations(user_id, include_past)


@db_tool
def _list_reservations(session: Session, user_id: str, include_past: bool) -> list:
    user = find_user(session, user_id)
    now = datetime.now()
    reservations = sorted(user.reservations, key=lambda r: r.experience.when)
    return [
        reservation_view(r) for r in reservations
        if include_past or (r.status == "reserved" and r.experience.when > now)
    ]


@mcp.tool(annotations=READ)
def search_experiences(query: str = "", location: str = "", limit: int = 5) -> dict:
    """Search upcoming events by keywords and by city, state or venue. Leave both empty to list the next events.
    Sold-out events are included and marked."""
    return _search_experiences(query, location, limit)


@db_tool
def _search_experiences(session: Session, query: str, location: str, limit: int) -> list:
    if not 1 <= limit <= 20:
        raise ToolError("INVALID_INPUT", "limit must be between 1 and 20.")
    words = [w for w in normalise(query).split() if len(w) > 2]
    matches = []
    for experience in session.query(Experience).filter(Experience.when > datetime.now()).order_by(Experience.when):
        text = normalise(f"{experience.title} {experience.description} {experience.location}")
        # Venues are named in the title ("Modern Art at MASP"), so a location may match any of the text.
        if normalise(location.strip()) not in text:
            continue
        hits = sum(word in text for word in words)
        if hits or not words:
            matches.append((hits, experience))
    matches.sort(key=lambda match: -match[0])  # stable, so equal matches stay in date order
    return [experience_view(experience) for _, experience in matches[:limit]]


# --- write tools -----------------------------------------------------------

@mcp.tool(annotations=WRITE)
def create_reservation(user_id: str, experience_id: str, check_only: bool = False) -> dict:
    """Reserve one place at an event for the customer."""
    return _create_reservation(user_id, experience_id, check_only=check_only)


@db_tool
def _create_reservation(session: Session, user_id: str, experience_id: str) -> dict:
    user = find_active_user(session, user_id)
    subscription = find_subscription(user)
    experience = session.get(Experience, experience_id)
    if experience is None or experience.when <= datetime.now():
        raise ToolError("NOT_FOUND", "No upcoming event has this ID.")

    if not covers(subscription, experience.when):
        raise ToolError("SUBSCRIPTION_INACTIVE", f"The subscription is {subscription.status} and does not cover this event.")
    if experience.is_premium and subscription.tier != "premium":
        raise ToolError("PAYMENT_REQUIRED", "This is a premium event. Basic members reserve it in the app, where the extra fee is paid.")
    if any(r.experience_id == experience_id and r.status == "reserved" for r in user.reservations):
        raise ToolError("ALREADY_RESERVED", "The customer already has a reservation for this event.")
    if quota_used(user, experience.when) >= subscription.monthly_quota:
        raise ToolError("QUOTA_EXCEEDED", f"All {subscription.monthly_quota} experiences for that month are used.")

    # Check and take the place in one statement, so two bookings cannot share the last one.
    taken = session.execute(
        update(Experience)
        .where(Experience.experience_id == experience_id, Experience.slots_available > 0)
        .values(slots_available=Experience.slots_available - 1)
    )
    if taken.rowcount == 0:
        raise ToolError("SOLD_OUT", "This event is sold out.")

    reservation = Reservation(
        reservation_id=uuid.uuid4().hex[:6], user_id=user_id, experience_id=experience_id, status="reserved"
    )
    session.add(reservation)
    session.flush()
    return reservation_view(reservation)


@mcp.tool(annotations=WRITE)
def cancel_reservation(user_id: str, reservation_id: str, check_only: bool = False) -> dict:
    """Cancel one of the customer's upcoming reservations."""
    return _cancel_reservation(user_id, reservation_id, check_only=check_only)


@db_tool
def _cancel_reservation(session: Session, user_id: str, reservation_id: str) -> dict:
    find_active_user(session, user_id)
    reservation = find_reservation(session, user_id, reservation_id)
    if reservation.status != "reserved":
        raise ToolError("INVALID_STATE", f"This reservation is already {reservation.status.replace('_', ' ')}.")
    notice = reservation.experience.when - datetime.now()
    if notice <= timedelta(0):
        raise ToolError("INVALID_STATE", "This event has already taken place.")

    returned = notice >= FREE_CANCELLATION
    reservation.status = "cancelled" if returned else "cancelled_late"
    session.execute(
        update(Experience)
        .where(Experience.experience_id == reservation.experience_id)
        .values(slots_available=Experience.slots_available + 1)
    )
    return {**reservation_view(reservation), "experience_returned_to_quota": returned}


@mcp.tool(annotations=WRITE)
def update_subscription(user_id: str, action: Literal["pause", "resume", "cancel"], check_only: bool = False) -> dict:
    """Pause, resume or cancel the customer's subscription. Cancelling takes effect at the end of the billing cycle."""
    return _update_subscription(user_id, action, check_only=check_only)


@db_tool
def _update_subscription(session: Session, user_id: str, action: str) -> dict:
    subscription = find_subscription(find_active_user(session, user_id))
    allowed = {
        "pause": (("active",), "paused"),
        "resume": (("paused",), "active"),
        "cancel": (("active", "paused"), "cancelled"),
    }
    if action not in allowed:
        raise ToolError("INVALID_INPUT", "action must be pause, resume or cancel.")
    allowed_from, new_status = allowed[action]
    if subscription.status not in allowed_from:
        raise ToolError("INVALID_STATE", f"Cannot {action} a subscription that is {subscription.status}.")

    previous, subscription.status = subscription.status, new_status
    if action == "cancel":
        subscription.ended_at = next_billing_date(subscription.started_at, datetime.now())
    return {
        "previous_status": previous,
        "status": new_status,
        "ends_on": subscription.ended_at.date().isoformat() if subscription.ended_at else None,
    }


@mcp.tool(annotations=WRITE)
def request_refund(user_id: str, reason: str, reservation_id: str | None = None, check_only: bool = False) -> dict:
    """Record a refund request for a support lead to review. This never issues money."""
    return _request_refund(user_id, reason, reservation_id, check_only=check_only)


@db_tool
def _request_refund(session: Session, user_id: str, reason: str, reservation_id: str | None) -> dict:
    find_user(session, user_id)
    reason = reason.strip()
    if not 5 <= len(reason) <= 500:
        raise ToolError("INVALID_INPUT", "reason must be between 5 and 500 characters.")
    if reservation_id:
        find_reservation(session, user_id, reservation_id)
    pending = session.query(RefundRequest).filter_by(
        user_id=user_id, reservation_id=reservation_id or None, status="pending_approval"
    ).first()
    if pending:
        raise ToolError("ALREADY_REQUESTED", f"Refund request {pending.refund_request_id} is already waiting for approval.")

    request = RefundRequest(
        refund_request_id=uuid.uuid4().hex[:6], user_id=user_id,
        reservation_id=reservation_id or None, reason=reason, status="pending_approval",
    )
    session.add(request)
    return {"refund_request_id": request.refund_request_id, "status": request.status}


if __name__ == "__main__":
    mcp.run(show_banner=False)
