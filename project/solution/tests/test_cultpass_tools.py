"""CultPass tools, called through the MCP client exactly as the agents call them."""
from datetime import datetime

import pytest

from agentic import config
from agentic.tools.cultpass_client import CultPassClient
from agentic.tools.cultpass_server import mcp, next_billing_date

WRITE_TOOLS = {"create_reservation", "cancel_reservation", "update_subscription", "request_refund"}


@pytest.fixture
def client(cultpass_db):
    client = CultPassClient(make_transport=lambda: mcp)  # same protocol, no separate process
    yield client
    client.close()


def ok(response):
    assert response["ok"], response
    assert response["error"] is None
    return response["data"]


def error_code(response):
    assert not response["ok"] and response["data"] is None
    assert response["error"]["message"]
    return response["error"]["code"]


# --- what the LLM can see ---

def test_schemas_hide_customer_id_and_mark_write_tools(client):
    schemas = client.tool_schemas()
    assert {s["name"] for s in schemas if not s["read_only"]} == WRITE_TOOLS
    assert len(schemas) == 7
    for schema in schemas:
        assert "user_id" not in schema["parameters"]["properties"]
        assert "user_id" not in schema["parameters"]["required"]


# --- reading ---

def test_profile(client):
    profile = ok(client.call("get_customer_profile", "premium"))
    assert profile["is_blocked"] is False
    assert profile["subscription"]["tier"] == "premium"
    assert "email" not in profile
    assert ok(client.call("get_customer_profile", "blocked"))["is_blocked"] is True


@pytest.mark.parametrize("customer, can_book", [
    ("premium", True), ("basic", True), ("leaving", True), ("paused", False), ("ended", False), ("blocked", False),
])
def test_profile_says_whether_the_customer_can_book(client, customer, can_book):
    assert ok(client.call("get_customer_profile", customer))["can_book_events"] is can_book


def test_unknown_customer(client):
    assert error_code(client.call("get_customer_profile", "nobody")) == "NOT_FOUND"


def test_reservations_hide_past_unless_asked(client):
    upcoming = {r["reservation_id"] for r in ok(client.call("list_reservations", "premium"))}
    everything = {r["reservation_id"] for r in ok(client.call("list_reservations", "premium", include_past=True))}
    assert upcoming == {"r-std", "r-soon"}
    assert everything == {"r-std", "r-soon", "r-past"}


def test_search_ignores_accents_and_marks_sold_out(client):
    found = ok(client.call("search_experiences", "premium", location="Sao Paulo"))
    assert {e["experience_id"] for e in found} == {"std", "vip"}
    assert ok(client.call("search_experiences", "premium", query="nonexistent")) == []
    assert ok(client.call("search_experiences", "premium", query="premiere"))[0]["sold_out"] is True


# --- reserving ---

def test_reserve_takes_one_slot(client, cultpass_db):
    assert ok(client.call("create_reservation", "basic", experience_id="std"))["status"] == "reserved"
    assert cultpass_db("select slots_available from experiences where experience_id='std'") == 4


@pytest.mark.parametrize("user, event, code", [
    ("blocked", "std", "ACCOUNT_BLOCKED"),
    ("paused", "std", "SUBSCRIPTION_INACTIVE"),
    ("ended", "std", "SUBSCRIPTION_INACTIVE"),
    ("basic", "vip", "PAYMENT_REQUIRED"),
    ("basic", "sold", "SOLD_OUT"),
    ("basic", "past", "NOT_FOUND"),
    ("basic", "missing", "NOT_FOUND"),
    ("premium", "std", "ALREADY_RESERVED"),
])
def test_reserve_refused(client, cultpass_db, user, event, code):
    before = cultpass_db("select count(*) from reservations")
    assert error_code(client.call("create_reservation", user, experience_id=event)) == code
    assert cultpass_db("select count(*) from reservations") == before


def test_quota_is_enforced(client, cultpass_db):
    # "full" has a quota of 1, used by "std". "last" is at the same time, so always in the same month.
    assert error_code(client.call("create_reservation", "full", experience_id="last")) == "QUOTA_EXCEEDED"


def test_last_place_is_sold_once(client, cultpass_db):
    ok(client.call("create_reservation", "basic", experience_id="last"))
    assert error_code(client.call("create_reservation", "premium", experience_id="last")) == "SOLD_OUT"
    assert cultpass_db("select slots_available from experiences where experience_id='last'") == 0


def test_cancelled_subscription_works_until_its_end_date(client):
    ok(client.call("create_reservation", "leaving", experience_id="std"))


# --- cancelling a reservation ---

def test_cancel_early_returns_experience(client, cultpass_db):
    result = ok(client.call("cancel_reservation", "premium", reservation_id="r-std"))
    assert result["status"] == "cancelled" and result["experience_returned_to_quota"] is True
    assert cultpass_db("select slots_available from experiences where experience_id='std'") == 6


def test_cancel_late_still_counts(client):
    result = ok(client.call("cancel_reservation", "premium", reservation_id="r-soon"))
    assert result["status"] == "cancelled_late" and result["experience_returned_to_quota"] is False


def test_cancel_twice_or_after_event(client):
    ok(client.call("cancel_reservation", "premium", reservation_id="r-std"))
    assert error_code(client.call("cancel_reservation", "premium", reservation_id="r-std")) == "INVALID_STATE"
    assert error_code(client.call("cancel_reservation", "premium", reservation_id="r-past")) == "INVALID_STATE"


def test_cannot_touch_another_customer(client, cultpass_db):
    assert error_code(client.call("cancel_reservation", "basic", reservation_id="r-std")) == "NOT_FOUND"
    assert error_code(client.call("request_refund", "basic", reason="Please refund", reservation_id="r-std")) == "NOT_FOUND"
    assert cultpass_db("select status from reservations where reservation_id='r-std'") == "reserved"


# --- subscription ---

def test_pause_then_resume(client, cultpass_db):
    assert ok(client.call("update_subscription", "premium", action="pause"))["status"] == "paused"
    assert ok(client.call("update_subscription", "premium", action="resume"))["status"] == "active"


def test_cancel_subscription_sets_future_end_date(client):
    result = ok(client.call("update_subscription", "premium", action="cancel"))
    assert result["status"] == "cancelled"
    assert result["ends_on"] >= datetime.now().date().isoformat()


@pytest.mark.parametrize("user, action, code", [
    ("premium", "resume", "INVALID_STATE"),
    ("ended", "resume", "INVALID_STATE"),
    ("ended", "cancel", "INVALID_STATE"),
    ("blocked", "cancel", "ACCOUNT_BLOCKED"),
    ("premium", "delete", "INVALID_INPUT"),
])
def test_subscription_change_refused(client, user, action, code):
    assert error_code(client.call("update_subscription", user, action=action)) == code


def test_billing_date_handles_short_months_and_year_end():
    assert next_billing_date(datetime(2026, 1, 31), datetime(2026, 2, 10)) == datetime(2026, 2, 28)
    assert next_billing_date(datetime(2026, 9, 14), datetime(2026, 12, 20)) == datetime(2027, 1, 14)


# --- refunds ---

def test_refund_is_only_recorded(client, cultpass_db):
    result = ok(client.call("request_refund", "premium", reason="I was charged twice"))
    assert result["status"] == "pending_approval"
    assert error_code(client.call("request_refund", "premium", reason="I was charged twice")) == "ALREADY_REQUESTED"
    assert error_code(client.call("request_refund", "basic", reason="  ")) == "INVALID_INPUT"
    assert cultpass_db("select count(*) from refund_requests") == 1


# --- failures ---

def test_unknown_tool_and_missing_argument(client):
    assert error_code(client.call("drop_tables", "premium")) == "UNKNOWN_TOOL"
    assert error_code(client.call("create_reservation", "premium")) == "INVALID_INPUT"


def test_missing_database(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CULTPASS_DB", tmp_path / "missing.db")
    assert error_code(client.call("get_customer_profile", "premium")) == "DATABASE_ERROR"
    assert not (tmp_path / "missing.db").exists()


def test_server_that_cannot_start():
    def broken():
        raise ConnectionError("no server")
    assert error_code(CultPassClient(make_transport=broken).call("get_customer_profile", "premium")) == "TOOL_UNAVAILABLE"


def test_real_server_process(cultpass_db):
    client = CultPassClient()  # starts the server as a separate process over stdio
    try:
        assert ok(client.call("get_customer_profile", "basic"))["name"] == "Basic"
    finally:
        client.close()
