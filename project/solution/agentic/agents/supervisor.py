"""Supervisor: decides which agent works next.

Routing is plain Python, so every decision can be explained, logged and tested without an LLM.
The rules match the numbered table in agentic/design/architecture.md, section 4.
"""
from datetime import datetime, timedelta
from typing import NamedTuple

from agentic import config
from agentic.agents.common import agent
from agentic.logbook import record
from agentic.state import TicketState

BLOCKED_CATEGORIES = {"account_access", "subscription", "billing", "reservation"}
# The articles say to escalate these when the usual advice did not help.
PERSISTENT_CATEGORIES = {"technical", "account_access"}
PRIVATE_INTENTS = {"account_lookup", "account_change", "refund"}
URGENCY_POINTS = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class Route(NamedTuple):
    next_step: str
    rule: int
    reason: str


def ticket_priority(classification: dict, opened_at: str | None, now: datetime | None = None) -> str:
    """Combine what the ticket says (urgency, sentiment), the customer's history and the ticket's age."""
    points = URGENCY_POINTS[classification["urgency"]]
    points += classification["sentiment"] == "angry"
    points += classification["repeat_issue"]
    if opened_at:
        age = (now or datetime.now()) - datetime.fromisoformat(opened_at)
        points += age > timedelta(hours=config.OLD_TICKET_HOURS)
    return "high" if points >= config.HIGH_PRIORITY_POINTS else "normal"


def required_confidence(priority: str) -> float:
    return config.MIN_CONFIDENCE_HIGH if priority == "high" else config.MIN_CONFIDENCE


def decide(state: TicketState) -> Route:
    """Return the first rule that matches."""
    if state.get("error"):
        return Route("escalation", 1, state["error"])
    if state.get("steps", 0) >= config.MAX_STEPS:
        return Route("escalation", 1, "Step limit reached")

    if state.get("draft"):
        confidence, needed = state.get("confidence"), required_confidence(state["priority"])
        if confidence is None:
            return Route("finalize", 2, "Reply makes no factual claims")
        if confidence >= needed:
            return Route("finalize", 2, f"Confidence {confidence:.2f} meets {needed:.2f}")
        return Route("escalation", 2, f"Confidence {confidence:.2f} is below {needed:.2f}")

    c = state.get("classification")
    if c is None:
        return Route("classifier", 3, "Ticket is not classified yet")
    if c["sensitive"]:
        return Route("escalation", 4, "Sensitive matter (legal, safety, fraud or privacy)")
    if c["wants_human"]:
        return Route("escalation", 4, "Customer asked for a person")
    # A pending change comes before small talk: "yes please" must run it, not get a polite answer.
    if state.get("pending_action") and not state["operations_done"]:
        if c["confirmation"] != "none":
            return Route("operations", 5, f"Customer answered '{c['confirmation']}' to the pending action")
        if c["message_type"] != "request":
            return Route("resolver", 5, "No clear answer to the pending action, ask again")
    if state["operations_done"]:
        if state.get("needs_human"):
            return Route("escalation", 6, state["needs_human"])
        return Route("resolver", 6, "Operations finished, write the reply")
    if c["message_type"] == "small_talk":
        return Route("resolver", 7, "Small talk")
    if state["profile"].get("is_blocked") and c["category"] in BLOCKED_CATEGORIES:
        return Route("escalation", 8, "Account is blocked")
    if c["urgency"] == "critical" and c["complexity"] == "complex":
        return Route("escalation", 9, "Critical and complex")
    if c["repeat_issue"] and c["category"] in PERSISTENT_CATEGORIES:
        return Route("escalation", 9, "The same problem is back after earlier advice")
    if state["channel"] == "social" and c["intent"] in PRIVATE_INTENTS:
        return Route("resolver", 10, "Account matter on a public channel, move to a private message")
    if c["message_type"] == "unclear":
        if state.get("clarifications", 0) >= 1:
            return Route("escalation", 11, "Still unclear after a clarifying question")
        return Route("resolver", 11, "Message is unclear, ask one question")
    if state.get("coverage") is None:
        return Route("knowledge", 12, "Knowledge base not searched yet")
    if state["coverage"] < config.MIN_COVERAGE:
        return Route("escalation", 13, "No relevant knowledge base article")
    if c["intent"] != "information":
        return Route("operations", 14, "Needs live data or a change")
    return Route("resolver", 15, "Articles answer the question")


@agent("supervisor")
def supervisor(state: TicketState) -> dict:
    update = {"steps": state.get("steps", 0) + 1}
    if state.get("classification"):
        update["priority"] = ticket_priority(state["classification"], state.get("opened_at"))
    route = decide({**state, **update})
    record(
        state["ticket_id"], "routed", "supervisor", next_step=route.next_step, rule=route.rule, reason=route.reason,
        priority=update.get("priority", state["priority"]), step=update["steps"],
    )
    return {**update, "next_step": route.next_step, "route_rule": route.rule, "route_reason": route.reason}
