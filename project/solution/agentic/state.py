"""Shared state of the graph. Everything is plain data, so each checkpoint can be read and inspected."""
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class TicketState(TypedDict, total=False):
    # Input. customer_id is needed for a new ticket; the others are optional.
    messages: Annotated[list[AnyMessage], add_messages]
    customer_id: str
    channel: str
    opened_at: str

    # Kept for the whole session (short-term memory)
    pending_action: dict | None  # a change waiting for the customer's yes
    clarifications: int          # clarifying questions asked in a row

    # Loaded by Intake
    ticket_id: str
    profile: dict                # account status and subscription
    memories: list[dict]         # long-term memory about this customer

    # Results of this message. Intake clears them at the start of every turn.
    classification: dict | None
    priority: str
    articles: list[dict]
    coverage: float | None       # None until the knowledge base has been searched
    operations_done: bool
    operations_note: str
    tool_results: list[dict]
    needs_human: str             # why a person is required, set by Operations
    draft: str
    asks_customer: bool
    groundedness: float | None
    confidence: float | None
    handoff: dict | None
    outcome: str                 # resolved, awaiting_customer, escalated or rejected
    error: str

    # Routing
    next_step: str
    route_rule: int
    route_reason: str
    steps: int
    trace: list[str]             # nodes visited for this message


def new_turn() -> dict[str, Any]:
    return {
        "classification": None, "priority": "normal", "articles": [], "coverage": None,
        "operations_done": False, "operations_note": "", "tool_results": [], "needs_human": "",
        "draft": "", "asks_customer": False, "groundedness": None, "confidence": None,
        "handoff": None, "outcome": "", "error": "",
        "next_step": "", "route_rule": 0, "route_reason": "", "steps": 0, "trace": [],
    }
