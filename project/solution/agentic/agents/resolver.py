"""Resolver: writes the customer reply from the evidence, then checks the reply against it."""
import re
from typing import Literal

from pydantic import BaseModel, Field

from agentic import config, llm
from agentic.agents.common import UNTRUSTED, agent, conversation, evidence, last_message, memories_text
from agentic.logbook import record
from agentic.state import TicketState

# Once the data has been shown, the question is answered. "Shall I book one?" does not keep the ticket open.
LOOKUP_INTENTS = {"account_lookup", "find_events"}
WRITE_TOOLS = {"create_reservation", "cancel_reservation", "update_subscription", "request_refund"}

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
    asks_customer: bool = Field(description="True only if support cannot continue without an answer. False for offers such as "
        "'let me know if it helps' or 'anything else?'.")


class SmallTalkCheck(BaseModel):
    claims_action: bool = Field(
        description="True if the reply says or promises that a booking, subscription, payment, refund or account "
        "change was made or will be made. Thanking, offering help and noting a preference are not such claims."
    )


class SentenceCheck(BaseModel):
    sentence: int = Field(description="The number of the sentence in the reply.")
    kind: Literal["instruction", "offer", "change_made", "fact", "other"] = Field(
        description="instruction: tells the customer what to do themselves, e.g. 'tap Reactivate in the app'. "
        "offer: what support can do, or what will happen if the customer agrees, e.g. 'I can cancel it for you', "
        "'if you confirm, it will be cancelled on 3 May'. "
        "change_made: says that support HAS made a change or is making it now, e.g. 'I've cancelled it', 'you're on the "
        "waiting list', 'your booking is confirmed'. other: a question or polite phrase. fact: any other statement."
    )
    evidence: str = Field(description="The words in the evidence that say this. Empty if there are none.")
    supported: bool = Field(description="True if the evidence says this, in any wording. Always true for kind other.")


class Review(BaseModel):
    checks: list[SentenceCheck] = Field(description="One check for every numbered sentence of the reply, in order.")
    asks_confirmation: bool = Field(description="True if the reply asks the customer to say yes or no to a change.")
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
not evidence for facts. When you suggest events, put the one that \
best fits the customer's known preferences first and say why it fits. Never claim a fit that is not there.

{UNTRUSTED}"""

SMALL_TALK = f"""You reply to small talk for CultPass customer support. Answer in one or two warm sentences and offer \
help if it fits. If the customer shared a preference, say that you have noted it. State no other facts about CultPass or \
the customer's account, and never say that something was done.

{UNTRUSTED}"""

CLARIFY = f"""You work in CultPass customer support. The customer's message is too unclear to act on. Ask one short, \
specific question to find out what they need. Give no advice and state no facts.

{UNTRUSTED}"""

CHECK_SMALL_TALK = "You check short, friendly replies from CultPass customer support before they are sent."

REVIEW = f"""You review customer support replies before they are sent. Check every numbered sentence of the reply \
against the evidence.

- Knowledge base articles are evidence for rules, and for instructions such as where to tap in the app.
- Tool results are evidence for this customer's account and for events. A refused tool call is evidence that the change \
is not possible, and for the reason it gives.
- The change waiting for confirmation is evidence for what support can do once the customer agrees, and for its result. \
It is not evidence that anything was done already.
- Notes from earlier tickets are evidence only for what the customer likes and what happened before.
- Wording may differ from the evidence, as long as the meaning is the same. Prices, dates, numbers and names must match.
- If one part of a sentence is not supported, the sentence is not supported.

{UNTRUSTED}"""


def confirmation_question(pending: dict) -> str:
    return f"Just to check before I change anything. {pending['summary']}. Shall I go ahead? (yes or no)"


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if re.search(r"\w", part)]


def review_reply(state: TicketState, reply: str) -> Review:
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(split_sentences(reply), start=1))
    return llm.ask(Review, REVIEW, (
        f"# Evidence\n{evidence(state)}\n\n## Notes from earlier tickets\n{memories_text(state)}\n\n"
        f"# Conversation\n{conversation(state)}\n\n# Reply to check\n{numbered}"
    ))


def unsupported(review: Review, reply: str, tool_results: list[dict]) -> list[str]:
    """The sentences that must not be sent.

    Whether a change was really made is not left to the LLM: there must be a successful write tool call.
    A sentence the reviewer skipped counts as unsupported.
    """
    change_made = any(r["tool"] in WRITE_TOOLS and r["result"]["ok"] for r in tool_results)
    passed = {c.sentence for c in review.checks if c.supported and (c.kind != "change_made" or change_made)}
    return [s for i, s in enumerate(split_sentences(reply), start=1) if i not in passed]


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
        check = llm.ask(SmallTalkCheck, CHECK_SMALL_TALK, f"Reply to check:\n{reply.message}")
        if check.claims_action:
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
        problems = unsupported(review, reply.message, state["tool_results"])
        groundedness = 1.0 - len(problems) / max(len(split_sentences(reply.message)), 1)
        if problems:
            groundedness = round(min(groundedness, config.MAX_UNSUPPORTED_SCORE), 2)
        coverage = config.COVERAGE_GRADES[review.coverage]
        confidence = min(groundedness, coverage)
        record(
            state["ticket_id"], "reply_drafted", "resolver", confidence=confidence, groundedness=groundedness,
            coverage=coverage, unsupported_statements=problems,
        )
        if groundedness >= config.MIN_CONFIDENCE:
            break
        correction = (
            f"\n\n## Your previous draft was rejected\n{reply.message}\n\nThese statements are not supported, so "
            "leave them out or correct them:\n" + "\n".join(f"- {s}" for s in problems)
        )
    draft, pending = reply.message, state.get("pending_action")
    if pending and state["operations_done"] and (problems or not review.asks_confirmation):
        # A prepared change must end in a clear question. This one is built from tool data, so it is always correct.
        draft, groundedness, coverage, confidence = confirmation_question(pending), 1.0, 1.0, 1.0
    return {
        "draft": draft,
        "asks_customer": bool(pending) or (
            reply.asks_customer and state["classification"]["intent"] not in LOOKUP_INTENTS
        ),
        "groundedness": groundedness,
        "coverage": coverage,
        "confidence": confidence,
    }
