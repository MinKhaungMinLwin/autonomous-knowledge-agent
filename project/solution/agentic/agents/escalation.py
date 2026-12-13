"""Escalation agent: hands the ticket to a person with everything they need."""
import logging

from pydantic import BaseModel, Field

from agentic import llm
from agentic.agents.common import UNTRUSTED, agent, conversation, last_message, to_json
from agentic.agents.resolver import CHANNEL_STYLE
from agentic.logbook import record
from agentic.state import TicketState
from agentic.tools.ticket_store import earlier_tickets

log = logging.getLogger(__name__)


class Handoff(BaseModel):
    summary: str = Field(description="Two or three sentences: what the customer needs and the relevant facts.")
    already_tried: list[str] = Field(description="Steps that really happened, according to the conversation or tool results.")
    suggested_next_step: str = Field(description="What the human agent should do first.")
    customer_reply: str = Field(description="Short reply to the customer, in the customer's language.")


INSTRUCTIONS = f"""You hand CultPass support tickets over to a human colleague.

For the colleague, write a factual summary. Include only what the ticket data shows. Call the customer by name or \
"they"; their gender is not known.

For the customer, write two or three sentences: acknowledge their specific problem and say it has been passed to the \
support team, who will follow up. Do not promise an outcome or a time. Do not suggest fixes, blame the customer, give \
the reason an account is restricted, or mention confidence scores and internal systems. If a tool result shows that a \
request was recorded, say so.

{UNTRUSTED}"""

FALLBACK_REPLY = (
    "Thanks for your message. I've passed it to our support team, and a colleague will follow up with you here."
)


def past_tickets(state: TicketState) -> list[dict]:
    """A short list for the human agent, who can open the full conversations."""
    try:
        tickets = earlier_tickets(state["customer_id"], exclude=state["ticket_id"])
    except Exception:
        log.exception("Earlier tickets could not be loaded")
        return []
    return [{k: t[k] for k in ("ticket_id", "date", "issue", "status")} for t in tickets]


@agent("escalation")
def escalation(state: TicketState) -> dict:
    c = state.get("classification") or {}
    facts = {
        "reason": state["route_reason"],
        "priority": state["priority"],
        "category": c.get("category"),
        "sentiment": c.get("sentiment"),
        "account": state.get("profile") or {},
        "articles_consulted": [a["title"] for a in state["articles"]],
        "tool_results": state["tool_results"],
        "rejected_draft": state["draft"] or None,
        "known_from_earlier_tickets": [m["content"] for m in state.get("memories", [])],
        "earlier_tickets": past_tickets(state),
    }
    try:
        result = llm.ask(Handoff, INSTRUCTIONS, (
            f"Reply style: {CHANNEL_STYLE.get(state['channel'], CHANNEL_STYLE['chat'])}\n\n"
            f"Ticket data:\n{to_json(facts)}\n\nConversation:\n{conversation(state)}"
        )).model_dump()
    except Exception:
        # Escalation must always work, even when the LLM is what failed.
        log.exception("Handoff summary failed, using the template")
        result = {
            "summary": f"Automatic summary unavailable. Customer wrote: {last_message(state)}",
            "already_tried": [],
            "suggested_next_step": "Read the conversation and contact the customer.",
            "customer_reply": FALLBACK_REPLY,
        }
    reply = result.pop("customer_reply")
    record(
        state["ticket_id"], "escalated", "escalation", reason=state["route_reason"], rule=state["route_rule"],
        priority=state["priority"], summary=result["summary"],
    )
    return {
        "handoff": {**facts, **result},
        "draft": reply,
        "outcome": "escalated",
        "pending_action": None,  # a person decides from here
    }
