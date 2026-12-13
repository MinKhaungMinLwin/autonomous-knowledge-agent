"""Resolver: writes the customer reply from the evidence, then checks the reply against it."""
from typing import Literal

from pydantic import BaseModel, Field

from agentic import config, llm
from agentic.agents.common import UNTRUSTED, agent, conversation, evidence, last_message, memories_text
from agentic.state import TicketState

CHANNEL_STYLE = {
    "chat": "Chat: two to four short sentences, friendly, no greeting line or signature.",
    "email": "Email: a greeting with the customer's first name, short paragraphs, signed 'The CultPass Support Team'.",
    "social": "Public social media: at most two sentences and no personal details.",
}


PRIVATE_MESSAGE = (
    "Thanks for reaching out! To protect your privacy we can't discuss account details here. "
    "Please send us a private message and we'll gladly help."
)
NOTHING_CHANGED = (
    "Sorry, I want to be sure I get this right, and I haven't changed anything yet. "
    "Could you tell me in one sentence what you'd like me to do?"
)


class Reply(BaseModel):
    message: str = Field(description="The reply to the customer, in the customer's language.")
    asks_customer: bool = Field(description="True if the reply asks something that must be answered to continue.")


class Review(BaseModel):
    asks_confirmation: bool = Field(description="True if the reply asks the customer to say yes or no to a change.")
    unsupported_statements: list[str] = Field(
        description="Factual statements in the reply that the evidence does not support. Empty if there are none."
    )
    groundedness: Literal["full", "mostly", "partly", "weakly", "none"] = Field(
        description="full: every factual statement is supported. mostly: only a harmless detail is not. "
        "partly: something that matters is not. weakly or none: most of it is not."
    )
    coverage: Literal["full", "mostly", "partly", "weakly", "none"] = Field(
        description="Does the reply deal with what the customer asked? full: yes, or it correctly asks for the "
        "confirmation or detail needed to continue, or correctly explains why it is not possible. "
        "mostly: apart from a minor detail. partly: an important part is left open. weakly or none: no."
    )


WRITE = f"""You write replies for CultPass customer support.

- State only facts found in the knowledge base articles or tool results. If something is not there, say you \
cannot confirm it. Never fill gaps from general knowledge.
- The articles are written for support staff. Speak to the customer directly and do not mention articles or tools.
- Tool results describe this customer. Prefer them over general advice.
- Follow the colleague's note. If a change is waiting for confirmation, say what will happen, including any \
consequence the articles mention, and ask for a yes or no. Never say it is already done.
- If no change is waiting, do not offer to make one. Do not offer anything this customer's account does not allow.
- Say a change was made only if a tool result shows it succeeded.
- Write dates in a natural form, such as "17 December at 3:54".
- What is known from earlier tickets may make the reply more personal or avoid repeating advice that failed. It is \
not evidence for facts.

{UNTRUSTED}"""

SMALL_TALK = f"""You reply to small talk for CultPass customer support. Answer in one or two warm sentences and offer \
help if it fits. State no facts about CultPass or the customer's account, and never say that something was done.

{UNTRUSTED}"""

CLARIFY = f"""You work in CultPass customer support. The customer's message is too unclear to act on. Ask one short, \
specific question to find out what they need. Give no advice and state no facts.

{UNTRUSTED}"""

REVIEW = f"""You are a strict reviewer of customer support replies. Compare the reply with the evidence. A statement \
is supported only if the evidence says it or it clearly follows from it. Saying that something was done, or will be \
done now, is a factual statement and needs a successful tool result for exactly that change. Polite phrases, offers to help and questions \
are not factual statements.

{UNTRUSTED}"""


def confirmation_question(pending: dict) -> str:
    return f"Just to check before I change anything: {pending['summary']}. Shall I go ahead? (yes or no)"


def review_reply(state: TicketState, reply: str) -> Review:
    return llm.ask(Review, REVIEW, (
        f"{evidence(state)}\n\n## Conversation\n{conversation(state)}\n\n"
        f"## Customer's latest message\n{last_message(state)}\n\n## Reply to review\n{reply}"
    ))


@agent("resolver")
def resolver(state: TicketState) -> dict:
    style = CHANNEL_STYLE.get(state["channel"], CHANNEL_STYLE["chat"])
    message_type = state["classification"]["message_type"]

    if state["route_rule"] == 10:
        return {"draft": PRIVATE_MESSAGE, "asks_customer": True}
    if message_type != "request" and not state["operations_done"]:
        if pending := state.get("pending_action"):
            return {"draft": confirmation_question(pending), "asks_customer": True}
        if message_type == "unclear":
            reply = llm.ask(Reply, CLARIFY, f"Style: {style}\n\nConversation:\n{conversation(state)}")
            return {"draft": reply.message, "asks_customer": True, "clarifications": state.get("clarifications", 0) + 1}
        reply = llm.ask(Reply, SMALL_TALK, f"Style: {style}\n\nConversation:\n{conversation(state)}")
        if review_reply(state, reply.message).unsupported_statements:
            # For example "I'll cancel that now", when nothing was prepared.
            return {"draft": NOTHING_CHANGED, "asks_customer": True}
        return {"draft": reply.message, "asks_customer": False}

    facts = evidence(state)
    request = (
        f"Style: {style}\n\nKnown from earlier tickets:\n{memories_text(state)}\n\n{facts}\n\n"
        f"## Note from your colleague\n{state['operations_note'] or 'None'}\n\n"
        f"## Conversation\n{conversation(state)}"
    )
    correction = ""
    for _ in range(config.MAX_DRAFTS):
        reply = llm.ask(Reply, WRITE, request + correction)
        review = review_reply(state, reply.message)
        groundedness = config.GROUNDEDNESS_GRADES[review.groundedness]
        coverage = config.COVERAGE_GRADES[review.coverage]
        confidence = min(groundedness, coverage)
        if groundedness >= config.MIN_CONFIDENCE:
            break
        correction = (
            f"\n\n## Your previous draft was rejected\n{reply.message}\n\nThese statements are not supported, so "
            "leave them out or correct them:\n" + "\n".join(f"- {s}" for s in review.unsupported_statements)
        )
    draft, pending = reply.message, state.get("pending_action")
    if pending and state["operations_done"] and not review.asks_confirmation:
        draft = confirmation_question(pending)  # a prepared change must always end in a clear question
    return {
        "draft": draft,
        "asks_customer": reply.asks_customer or bool(pending),
        "groundedness": groundedness,
        "coverage": coverage,
        "confidence": confidence,
    }
