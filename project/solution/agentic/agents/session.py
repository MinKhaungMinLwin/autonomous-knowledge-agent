"""Intake and Finalize: the two plain nodes around the agents. They load and save, and never route."""
import logging
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from agentic.config import PENDING_ACTION_TURNS
from agentic.agents.common import to_json
from agentic.agents.memory import save_memories
from agentic.logbook import record
from agentic.state import TicketState, new_turn
from agentic.tools import memory_store, ticket_store
from agentic.tools.cultpass_client import get_client

log = logging.getLogger(__name__)


def reject(ticket_id: str, message: str, reason: str) -> dict:
    record(ticket_id, "ticket_rejected", "intake", reason=reason)
    return {**new_turn(), "outcome": "rejected", "trace": ["intake"], "messages": [AIMessage(message)]}


def intake(state: TicketState, config: RunnableConfig) -> dict:
    """Validate the message, open the ticket, and load what is known about the customer."""
    ticket_id = str(config["configurable"]["thread_id"])
    messages = state.get("messages") or []
    if not messages or not isinstance(messages[-1], HumanMessage) or not messages[-1].text.strip():
        return reject(ticket_id, "I didn't receive a message. How can I help you?", "Empty message")

    channel = state.get("channel") or "chat"
    try:
        opened_at = datetime.fromisoformat(state["opened_at"]) if state.get("opened_at") else None
        ticket = ticket_store.open_ticket(ticket_id, state.get("customer_id"), channel, opened_at)
        ticket_store.add_message(ticket_id, "user", messages[-1].text)
    except ticket_store.TicketError as error:
        return reject(ticket_id, str(error), str(error))
    except Exception:
        log.exception("Ticket %s could not be opened", ticket_id)
        return reject(
            ticket_id, "Sorry, we have a technical problem and couldn't open your ticket. Please try again later.",
            "Ticket database unavailable",
        )

    update = {**new_turn(), **ticket, "ticket_id": ticket_id, "memories": [], "trace": ["intake"]}

    # An action the customer ignores is forgotten, so that a much later "yes" cannot trigger it.
    if pending := state.get("pending_action"):
        age = pending["age"] + 1
        update["pending_action"] = {**pending, "age": age} if age <= PENDING_ACTION_TURNS else None

    profile = get_client().call("get_customer_profile", ticket["customer_id"])
    if profile["ok"]:
        update["profile"] = profile["data"]
    else:
        update["profile"] = {}
        update["error"] = f"Account lookup failed: {profile['error']['message']}"
        record(ticket_id, "error", "intake", error=profile["error"]["code"], message=profile["error"]["message"])

    try:
        update["memories"] = memory_store.recall(ticket["customer_id"], messages[-1].text, current_ticket=ticket_id)
    except Exception as error:
        # Memory makes replies better, but a ticket can be handled without it.
        log.exception("Memories could not be recalled")
        record(ticket_id, "error", "intake", error=type(error).__name__, message="Memories could not be recalled")
    record(
        ticket_id, "ticket_received", "intake", customer_id=ticket["customer_id"], channel=ticket["channel"],
        turn=sum(isinstance(m, HumanMessage) for m in messages), memories=[m["content"] for m in update["memories"]],
    )
    return update


def finalize(state: TicketState) -> dict:
    """Save the reply and the ticket status, and add the reply to the conversation."""
    outcome = state.get("outcome") or ("awaiting_customer" if state["asks_customer"] else "resolved")
    c = state.get("classification") or {}
    is_request = c.get("message_type") == "request"
    try:
        if state.get("handoff"):
            ticket_store.add_message(state["ticket_id"], "system", "Handoff\n" + to_json(state["handoff"]))
        ticket_store.add_message(state["ticket_id"], "ai", state["draft"])
        ticket_store.update_ticket(
            state["ticket_id"], outcome,
            c["category"] if is_request else None, c["tags"] if is_request else [],
        )
    except Exception:
        # The customer still gets the reply.
        log.exception("Ticket %s could not be saved", state["ticket_id"])
        record(state["ticket_id"], "error", "finalize", error="Ticket could not be saved")
    try:
        save_memories(state, outcome)
    except Exception as error:
        log.exception("Memories could not be saved")
        record(state["ticket_id"], "error", "finalize", error=type(error).__name__, message="Memories could not be saved")
    record(
        state["ticket_id"], "ticket_closed" if outcome != "awaiting_customer" else "awaiting_customer", "finalize",
        outcome=outcome, confidence=state.get("confidence"), priority=state["priority"],
        articles=[a["title"] for a in state["articles"]], tools=[r["tool"] for r in state["tool_results"]],
        path=state["trace"] + ["finalize"],
    )
    return {
        "outcome": outcome,
        "trace": state["trace"] + ["finalize"],
        "messages": [AIMessage(state["draft"])],
    }
