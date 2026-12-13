"""Operations agent: looks up account data and handles changes.

The LLM can run read tools freely. When it asks for a write tool, nothing is executed: the request is
stored as `pending_action`, and code runs it only after the customer says yes.
"""
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agentic import config, llm
from agentic.agents.common import UNTRUSTED, agent, conversation, evidence, memories_text, to_json
from agentic.logbook import record
from agentic.state import TicketState
from agentic.tools.cultpass_client import get_client

# Other errors, such as SOLD_OUT, are normal answers that the Resolver can explain.
NEEDS_HUMAN_CODES = {"TOOL_UNAVAILABLE", "DATABASE_ERROR", "UNKNOWN_TOOL", "ACCOUNT_BLOCKED"}

CHANGE_INTENTS = {"account_change", "refund"}
REMINDER = (
    "You finished without preparing a change. If exactly one change fits the request, call its tool now. "
    "Otherwise repeat in one sentence what must be asked, or why it is not possible."
)

INSTRUCTIONS = f"""You are the operations agent of CultPass support. Use the tools to collect the account data \
needed for the customer's latest message, and to prepare a change if the customer asked for one.

- Call only the tools this request needs. The customer's profile is already provided.
- Tools that make changes do not run immediately. Calling one prepares the change, and the customer is then asked \
to confirm it. Prepare at most one change.
- Prepare a change only if the customer asked support to do it. If they ask how something works, do not. If they did \
ask, prepare it yourself instead of sending them to the app.
- Before cancelling a reservation, list the reservations. Before reserving, search for the event. Use IDs exactly as \
the tools return them.
- If several reservations or events could be meant, do not guess. Finish by saying what must be asked. If only one \
fits, prepare the change for that one.
- Never ask for confirmation in words. Preparing the change is what makes the system ask.
- Do not prepare a change that the data or articles show is not possible.
- Use known preferences when searching for events, unless the customer asks for something else.
- When done, reply with one or two sentences for your colleague, who writes the reply to the customer.

{UNTRUSTED}"""


def items(tool_results: list[dict], tool: str, key: str) -> dict[str, dict]:
    """Items returned by a tool in this run, by their ID."""
    return {
        item[key]: item
        for r in tool_results if r["tool"] == tool and r["result"]["ok"]
        for item in r["result"]["data"]
    }


def readable(when: str) -> str:
    moment = datetime.fromisoformat(when)
    return f"{moment.day} {moment:%B} at {moment:%H:%M}"


def describe_change(tool: str, arguments: dict, tool_results: list[dict]) -> str | None:
    """Describe the change in words, using data from the tools. None means the ID was not looked up first."""
    if tool == "create_reservation":
        event = items(tool_results, "search_experiences", "experience_id").get(arguments.get("experience_id"))
        return event and f"Reserve '{event['title']}' in {event['location']} on {readable(event['when'])}"
    if tool == "cancel_reservation":
        booking = items(tool_results, "list_reservations", "reservation_id").get(arguments.get("reservation_id"))
        return booking and f"Cancel the reservation for '{booking['title']}' on {readable(booking['when'])}"
    if tool == "update_subscription":
        return f"{str(arguments.get('action', '')).capitalize()} the CultPass subscription"
    return f"Send a refund request to a support lead for review. Reason: {arguments.get('reason')}"


def refused(tool_results: list[dict]) -> bool:
    return any(r["tool"].startswith("check ") for r in tool_results)


def run_tool(state: TicketState, name: str, arguments: dict, check_only: bool = False) -> dict:
    """Call a tool for the customer on this ticket, and log it."""
    extra = {"check_only": True} if check_only else {}
    result = get_client().call(name, state["customer_id"], **{**arguments, **extra})
    record(
        state["ticket_id"], "tool_called", "operations", tool=name, arguments=arguments, check_only=check_only,
        ok=result["ok"], error=result["error"],
    )
    return result


def human_reason(call: dict) -> str:
    error = call["result"]["error"]
    if error and error["code"] in NEEDS_HUMAN_CODES:
        return f"{call['tool']} failed: {error['message']}"
    if call["tool"] == "request_refund" and not error:
        return "Refund request needs approval from a support lead"
    return ""


def answer_pending(state: TicketState) -> dict:
    """Run the change the customer confirmed, or drop the one they declined. No LLM is involved."""
    action = state["pending_action"]
    update = {
        "pending_action": None, "operations_done": True,
        "articles": action["articles"], "coverage": action["coverage"],
    }
    if state["classification"]["confirmation"] == "no":
        # The policy for a change that will not happen would only confuse the reply.
        return {**update, "articles": [], "operations_note": (
            f"The customer declined this change, so nothing was changed and everything stays as it was: {action['summary']}"
        )}
    call = {
        "tool": action["tool"], "arguments": action["arguments"],
        "result": run_tool(state, action["tool"], action["arguments"]),
    }
    outcome = "The customer confirmed and it is done" if call["result"]["ok"] else "The change was refused"
    return {
        **update, "tool_results": [call], "needs_human": human_reason(call),
        "operations_note": f"{outcome}: {action['summary']}",
    }


@agent("operations")
def operations(state: TicketState) -> dict:
    if state.get("pending_action") and state["classification"]["confirmation"] != "none":
        return answer_pending(state)

    schemas = get_client().tool_schemas()
    read_only = {s["name"]: s["read_only"] for s in schemas}
    may_change = state["classification"]["intent"] in CHANGE_INTENTS
    # "Is my subscription active?" must not end in an offer to change it, so questions get read tools only.
    tools = [
        {k: s[k] for k in ("name", "description", "parameters")} for s in schemas if s["read_only"] or may_change
    ]
    messages = [
        SystemMessage(INSTRUCTIONS),
        HumanMessage(
            f"Known about this customer from earlier tickets:\n{memories_text(state)}\n\n"
            f"{evidence({**state, 'pending_action': None})}\n\n## Conversation\n{conversation(state)}"
        ),
    ]
    results, change, reminded = [], None, False

    for _ in range(config.MAX_TOOL_ROUNDS):
        answer = llm.ask_with_tools(messages, tools)
        messages.append(answer)
        if not answer.tool_calls:
            if may_change and not reminded and not refused(results):
                reminded = True
                messages.append(HumanMessage(REMINDER))
                continue
            break
        for call in answer.tool_calls:
            name, arguments = call["name"], call["args"]
            if read_only.get(name, True):
                result = run_tool(state, name, arguments)
                results.append({"tool": name, "arguments": arguments, "result": result})
                reply = to_json(result)
            elif not may_change:
                reply = "Not prepared: the customer did not ask for a change."
            elif change:
                reply = "Not prepared: only one change at a time."
            elif not (summary := describe_change(name, arguments, results)):
                reply = "Not prepared: this ID was not returned by a tool. Look it up first."
            else:
                # Try it without saving, so the customer is never asked to confirm something impossible.
                check = run_tool(state, name, arguments, check_only=True)
                if check["ok"]:
                    change = {
                        "tool": name, "arguments": arguments, "summary": summary, "preview": check["data"],
                        "age": 0, "articles": state["articles"], "coverage": state["coverage"],
                    }
                    reply = "Prepared. The customer will be asked to confirm. Nothing has changed yet."
                else:
                    results.append({"tool": f"check {name}", "arguments": arguments, "result": check})
                    reply = f"Not possible: {check['error']['message']}"
            messages.append(ToolMessage(reply, tool_call_id=call["id"]))
        if change:
            break

    if change:
        note = f"Ask the customer to confirm: {change['summary']}"
    else:
        note = f"No change is prepared, so do not offer one. {messages[-1].text}"
        if state["classification"]["intent"] == "find_events" and not state["profile"].get("can_book_events"):
            status = (state["profile"].get("subscription") or {}).get("status", "missing")
            note += (
                f"\nThis customer cannot book now, because their subscription is {status}. Tell them that booking needs "
                "an active subscription. Do not ask whether they want to book."
            )
    return {
        "operations_done": True,
        "operations_note": note,
        "tool_results": results,
        "needs_human": next(filter(None, map(human_reason, results)), ""),
        # A new change replaces an older unanswered one.
        "pending_action": change or state.get("pending_action"),
    }
