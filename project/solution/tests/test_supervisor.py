"""Every routing rule in agentic/design/architecture.md, section 4."""
from datetime import datetime, timedelta

import pytest

from agentic import config
from agentic.agents.supervisor import decide, ticket_priority
from agentic.state import new_turn

REQUEST = {
    "message_type": "request", "category": "subscription", "intent": "information", "urgency": "medium",
    "sentiment": "neutral", "complexity": "simple", "wants_human": False, "sensitive": False,
    "repeat_issue": False,
    "confirmation": "none", "search_query": "q", "tags": [],
}
PENDING = {"tool": "update_subscription"}


def state(classified=True, **changes):
    labels = {k: changes.pop(k) for k in list(changes) if k in REQUEST}
    base = {**new_turn(), "profile": {"is_blocked": False}, "channel": "chat", "pending_action": None, "clarifications": 0}
    return {**base, "classification": {**REQUEST, **labels} if classified else None, **changes}


@pytest.mark.parametrize("ticket, next_step, rule", [
    (state(error="knowledge failed"), "escalation", 1),
    (state(steps=config.MAX_STEPS), "escalation", 1),
    (state(draft="Hi"), "finalize", 2),
    (state(draft="Hi", confidence=0.7), "finalize", 2),
    (state(draft="Hi", confidence=0.5), "escalation", 2),
    (state(draft="Hi", confidence=0.7, priority="high"), "escalation", 2),
    (state(classified=False), "classifier", 3),
    (state(sensitive=True), "escalation", 4),
    (state(wants_human=True), "escalation", 4),
    (state(pending_action=PENDING, confirmation="yes", message_type="small_talk"), "operations", 5),
    (state(pending_action=PENDING, confirmation="no"), "operations", 5),
    (state(pending_action=PENDING, message_type="unclear"), "resolver", 5),
    (state(operations_done=True, needs_human="Refund"), "escalation", 6),
    (state(operations_done=True, message_type="small_talk"), "resolver", 6),
    (state(message_type="small_talk"), "resolver", 7),
    (state(profile={"is_blocked": True}, category="account_access"), "escalation", 8),
    (state(urgency="critical", complexity="complex"), "escalation", 9),
    (state(repeat_issue=True, category="technical"), "escalation", 9),
    (state(repeat_issue=True, category="reservation"), "knowledge", 12),
    (state(channel="social", intent="account_lookup"), "resolver", 10),
    (state(message_type="unclear"), "resolver", 11),
    (state(message_type="unclear", clarifications=1), "escalation", 11),
    (state(), "knowledge", 12),
    (state(coverage=0.4), "escalation", 13),
    (state(coverage=1.0, intent="account_change"), "operations", 14),
    (state(coverage=1.0), "resolver", 15),
])
def test_rule(ticket, next_step, rule):
    route = decide(ticket)
    assert (route.next_step, route.rule) == (next_step, rule)
    assert route.reason


def test_blocked_customer_can_still_ask_general_questions():
    assert decide(state(profile={"is_blocked": True}, category="policy")).next_step == "knowledge"


def test_repeated_problem_raises_priority():
    assert ticket_priority({**REQUEST, "urgency": "high"}, None) == "normal"
    assert ticket_priority({**REQUEST, "urgency": "high", "repeat_issue": True}, None) == "high"


def test_question_about_pending_change_is_answered():
    assert decide(state(pending_action=PENDING)).next_step == "knowledge"


@pytest.mark.parametrize("urgency, sentiment, hours_open, expected", [
    ("medium", "neutral", 0, "normal"),
    ("high", "neutral", 0, "normal"),
    ("high", "angry", 0, "high"),
    ("high", "neutral", 72, "high"),
    ("critical", "neutral", 0, "high"),
    ("low", "angry", 72, "normal"),
])
def test_priority_uses_content_and_age(urgency, sentiment, hours_open, expected):
    now = datetime(2026, 1, 10)
    labels = {**REQUEST, "urgency": urgency, "sentiment": sentiment}
    assert ticket_priority(labels, (now - timedelta(hours=hours_open)).isoformat(), now) == expected
