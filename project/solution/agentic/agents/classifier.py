"""Classifier: turns a customer message into structured labels that the Supervisor can route on."""
from typing import Literal

from pydantic import BaseModel, Field

from agentic import llm
from agentic.agents.common import UNTRUSTED, agent, conversation, last_message, memories_text
from agentic.logbook import record
from agentic.state import TicketState


class Classification(BaseModel):
    message_type: Literal["request", "small_talk", "unclear"] = Field(
        description="small_talk: greeting, thanks or goodbye with no request. An answer to a question that support "
        "asked is not small talk, it is a request. A customer who only shares a preference, e.g. 'I prefer weekend "
        "events', is making small talk. "
        "unclear: a problem is mentioned but it is impossible to tell what it is about, even using the "
        "conversation. request: everything else, including any question, even one unrelated to CultPass."
    )
    category: Literal[
        "account_access", "subscription", "billing", "reservation", "events", "technical", "policy", "other"
    ] = Field(
        description="account_access: login, password, blocked account, changing name or email. "
        "subscription: plans, pausing, cancelling, quota. billing: payments, invoices, refunds. "
        "reservation: anything about the customer's own bookings, including 'what have I booked?'. "
        "events: finding events. "
        "technical: app faults. policy: rules, guests, privacy. other: anything else."
    )
    urgency: Literal["low", "medium", "high", "critical"] = Field(
        description="low: general question. medium: a normal problem or request. high: blocks something happening "
        "within about a day, or money is at stake. critical: immediate serious harm or loss."
    )
    sentiment: Literal["positive", "neutral", "frustrated", "angry"]
    complexity: Literal["simple", "moderate", "complex"] = Field(
        description="simple: one clear question or request. moderate: needs several steps. "
        "complex: several linked problems."
    )
    intent: Literal["information", "account_lookup", "account_change", "refund", "find_events"] = Field(
        description="What the customer wants support to do. "
        "information: explain something, e.g. 'how do I cancel?', 'what's in my plan?', 'the app crashes'. "
        "account_lookup: check their own records, e.g. 'what have I booked?', 'how many do I have left?', 'is my "
        "subscription active?', 'which plan am I on?'. "
        "account_change: do something for them, e.g. 'cancel my subscription', 'please pause my plan', "
        "'book me the samba night', 'cancel my booking'. "
        "refund: they want money back. "
        "find_events: look for events, e.g. 'anything on in Rio this week?', 'is the museum visit sold out?'."
    )
    wants_human: bool = Field(
        description="True only if the customer wants a human INSTEAD OF an automated assistant, e.g. 'connect me with an "
        "agent', 'I want your manager'. Words like 'someone', 'anybody' or 'nobody' are ordinary ways to ask for help "
        "or complain, so they are False on their own, e.g. 'could anyone sort out my booking?'. Anger, urgency and "
        "demands are also False."
    )
    sensitive: bool = Field(
        description="True for legal threats, physical safety, suspected fraud or a stolen account, and requests "
        "to delete or export personal data. Ordinary complaints and refund requests are not sensitive."
    )
    repeat_issue: bool = Field(
        description="True only if the customer has the same PROBLEM again that an earlier ticket already dealt with, "
        "e.g. the app crashes again or they cannot log in again. False for repeated questions, bookings or other "
        "ordinary requests, and if nothing is known from earlier tickets."
    )
    confirmation: Literal["yes", "no", "different", "none"] = Field(
        description="Only when a change is waiting for confirmation. yes: the latest message clearly agrees to "
        "exactly that change. no: it declines and wants nothing else. different: the customer wants another change "
        "instead, e.g. 'actually the other one'. none: anything else, such as a question about the change."
    )
    search_query: str = Field(
        description="A short standalone English question for searching help articles, using the conversation to "
        "fill in what 'it' or 'that' refers to. Keep the specific thing asked about, but for bookings, changes and "
        "lookups name the type of task instead of the event, e.g. 'How to reserve an event', 'How to cancel a "
        "reservation', 'How to see my reservations', 'How to find events'."
    )
    tags: list[str] = Field(description="One to three short lower-case topic tags.")


INSTRUCTIONS = f"""You classify messages sent to the support team of CultPass, a subscription for cultural \
events. Classify the customer's LATEST message. Use the earlier conversation and what is known about the customer \
only to understand it.

{UNTRUSTED}"""


@agent("classifier")
def classifier(state: TicketState) -> dict:
    pending = state.get("pending_action")
    result = llm.ask(Classification, INSTRUCTIONS, (
        f"Known about this customer from earlier tickets:\n{memories_text(state)}\n\n"
        f"Change waiting for confirmation: {pending['summary'] if pending else 'None'}\n\n"
        f"Conversation:\n{conversation(state)}\n\n"
        f"Latest message:\n{last_message(state)}"
    )).model_dump()
    if not pending:
        result["confirmation"] = "none"
    if not state.get("memories"):
        result["repeat_issue"] = False  # there is no earlier ticket it could repeat
    update = {"classification": result}
    if result["confirmation"] == "different":
        # Forget the old change and treat the message as a new request.
        result["confirmation"] = "none"
        update["pending_action"] = None
    if result["message_type"] == "request":
        update["clarifications"] = 0
    record(state["ticket_id"], "classified", "classifier", **{k: v for k, v in result.items() if k != "search_query"})
    return update
