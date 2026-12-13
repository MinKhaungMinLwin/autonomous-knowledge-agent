"""Full graph runs. The LLM is scripted; the graph, tools, databases and memory are real."""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from agentic import config, llm
from agentic.agents import knowledge, operations, session
from agentic.agents.classifier import Classification
from agentic.agents.escalation import FALLBACK_REPLY, Handoff
from agentic.agents.knowledge import ArticleGrade
from agentic.agents.resolver import NOTHING_CHANGED, PRIVATE_MESSAGE, Reply, Review
from agentic.tools.cultpass_client import CultPassClient
from agentic.tools.cultpass_server import mcp
from agentic.tools.knowledge_search import Article
from agentic.workflow import build_graph
from data.models import udahub
from tests.test_supervisor import REQUEST

ARTICLE = Article("1", "Help article", "Plans include 4 experiences.", "plans", 0.6)


def call(name, **arguments):
    return AIMessage("", tool_calls=[{"name": name, "args": arguments, "id": name}])


class FakeLLM:
    """Answers from defaults. A test changes `labels`, `answers` or `tool_calls` for its scenario."""

    def __init__(self):
        self.labels = {}
        self.answers = {
            ArticleGrade: {"reasoning": "", "useful_articles": [1], "coverage": "full"},
            Reply: {"message": "Here is your answer.", "asks_customer": False},
            Review: {"asks_confirmation": True, "unsupported_statements": [], "groundedness": "full", "coverage": "full"},
            Handoff: {"summary": "Needs help.", "already_tried": [], "suggested_next_step": "Call.", "customer_reply": "Passed on."},
        }
        self.tool_calls = []
        self.asked = []  # (schema, content) of every request

    def ask(self, schema, instructions, content):
        self.asked.append((schema, content))
        answer = {**REQUEST, **self.labels} if schema is Classification else self.answers[schema]
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return schema(**answer)

    def ask_with_tools(self, messages, tools):
        self.tool_prompt = messages[1].text
        return self.tool_calls.pop(0) if self.tool_calls else AIMessage("All done.")


@pytest.fixture
def fake(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "ask", fake.ask)
    monkeypatch.setattr(llm, "ask_with_tools", fake.ask_with_tools)
    return fake


@pytest.fixture
def hub(tmp_path, monkeypatch):
    path = tmp_path / "udahub.db"
    monkeypatch.setattr(config, "UDAHUB_DB", path)
    engine = create_engine(f"sqlite:///{path}")
    udahub.Base.metadata.create_all(engine)
    with Session(engine) as s, s.begin():
        s.add(udahub.Account(account_id="cultpass", account_name="CultPass"))
        for uid in ("premium", "basic", "blocked"):
            s.add(udahub.User(user_id=f"hub-{uid}", account_id="cultpass", external_user_id=uid, user_name=uid))

    def rows(sql):
        with engine.connect() as connection:
            return connection.exec_driver_sql(sql).all()

    yield rows
    engine.dispose()


@pytest.fixture
def send(cultpass_db, hub, fake, monkeypatch):
    client = CultPassClient(make_transport=lambda: mcp)
    for module in (operations, session):
        monkeypatch.setattr(module, "get_client", lambda: client)
    knowledge_base = type("FakeKnowledgeBase", (), {"search": lambda self, query: [ARTICLE]})()
    monkeypatch.setattr(knowledge, "get_knowledge_base", lambda: knowledge_base)
    graph = build_graph(InMemorySaver())

    def send(text, customer="premium", thread="t1", labels=None, **extra):
        fake.labels = labels or {}
        return graph.invoke(
            {"messages": [HumanMessage(text)], "customer_id": customer, **extra},
            {"configurable": {"thread_id": thread}},
        )

    send.graph = graph
    yield send
    client.close()


def agents(result):
    return [name for name in result["trace"] if name not in ("supervisor", "intake", "finalize")]


CHANGE = {"intent": "account_change"}
YES = {"confirmation": "yes", "message_type": "small_talk"}


# --- resolving and escalating ---

def test_question_is_resolved_from_an_article(send, hub):
    result = send("What's in my plan?")
    assert agents(result) == ["classifier", "knowledge", "resolver"]
    assert result["outcome"] == "resolved" and result["confidence"] == 1.0
    assert result["messages"][-1].text == "Here is your answer."
    assert hub("select role, content from ticket_messages order by created_at") == [
        ("user", "What's in my plan?"), ("ai", "Here is your answer.")]
    assert hub("select status, main_issue_type from ticket_metadata") == [("resolved", "subscription")]


def test_no_article_escalates_with_handoff(send, fake, hub):
    fake.answers[ArticleGrade] = {"reasoning": "", "useful_articles": [], "coverage": "none"}
    result = send("Do you sell gift cards?")
    assert agents(result) == ["classifier", "knowledge", "escalation"]
    assert result["outcome"] == "escalated"
    assert result["handoff"]["reason"] == "No relevant knowledge base article"
    saved = hub("select content from ticket_messages where role='system'")[0][0]
    assert json.loads(saved.removeprefix("Handoff\n"))["summary"] == "Needs help."


def test_blocked_account_goes_straight_to_a_person(send):
    result = send("I can't log in", customer="blocked", labels={"category": "account_access"})
    assert agents(result) == ["classifier", "escalation"]


def test_unsupported_reply_is_corrected_once(send, fake):
    good = fake.answers[Review]
    bad = {**good, "groundedness": "partly", "unsupported_statements": ["It is free."]}
    fake.answers[Review] = [bad, good]
    assert send("Question")["outcome"] == "resolved"
    fake.answers[Review] = [bad, bad]
    result = send("Question", thread="t2")
    assert result["outcome"] == "escalated" and result["confidence"] == 0.5


def test_escalated_ticket_stays_escalated(send, hub):
    send("Get me a person", labels={"wants_human": True})
    send("thanks", labels={"message_type": "small_talk"})
    assert hub("select status from ticket_metadata") == [("escalated",)]


def test_unclear_message_gets_one_question_then_a_person(send):
    assert send("It broke", labels={"message_type": "unclear"})["outcome"] == "awaiting_customer"
    assert send("It broke", labels={"message_type": "unclear"})["outcome"] == "escalated"


# --- changes need a yes ---

def prepare_cancellation(send, fake):
    fake.tool_calls = [call("list_reservations"), call("cancel_reservation", reservation_id="r-std")]
    return send("Cancel my museum visit", labels=CHANGE)


def test_change_runs_only_after_yes(send, fake, cultpass_db):
    status = "select status from reservations where reservation_id='r-std'"
    result = prepare_cancellation(send, fake)
    assert result["outcome"] == "awaiting_customer"
    assert result["pending_action"]["preview"]["experience_returned_to_quota"] is True
    assert cultpass_db(status) == "reserved"

    result = send("yes please", labels=YES)
    assert agents(result) == ["classifier", "operations", "resolver"]
    assert result["tool_results"][0]["result"]["ok"] and result["pending_action"] is None
    assert cultpass_db(status) == "cancelled"


def test_no_drops_the_change(send, fake, cultpass_db):
    prepare_cancellation(send, fake)
    assert send("no", labels={"confirmation": "no"})["pending_action"] is None
    send("yes", labels=YES)
    assert cultpass_db("select status from reservations where reservation_id='r-std'") == "reserved"


def test_unclear_answer_asks_again_and_old_changes_expire(send, fake):
    prepare_cancellation(send, fake)
    for _ in range(config.PENDING_ACTION_TURNS):
        result = send("hmm", labels={"message_type": "unclear"})
        assert "Shall I go ahead?" in result["messages"][-1].text
    assert send("hmm", labels={"message_type": "unclear"})["pending_action"] is None


def test_different_request_replaces_the_change(send, fake):
    prepare_cancellation(send, fake)
    fake.tool_calls = [call("list_reservations"), call("cancel_reservation", reservation_id="r-soon")]
    result = send("the concert instead", labels={**CHANGE, "confirmation": "different"})
    assert result["pending_action"]["arguments"] == {"reservation_id": "r-soon"}


def test_impossible_change_is_never_offered(send, fake):
    fake.tool_calls = [call("update_subscription", action="resume")]
    result = send("Resume my plan", labels=CHANGE)
    assert result["pending_action"] is None
    assert result["tool_results"][0]["result"]["error"]["code"] == "INVALID_STATE"


def test_made_up_id_is_rejected(send, fake):
    fake.tool_calls = [call("cancel_reservation", reservation_id="r-std")]  # never looked up
    assert send("Cancel it", labels=CHANGE)["pending_action"] is None


def test_prepared_change_always_ends_in_a_question(send, fake):
    fake.answers[Reply]["message"] = "I will cancel it now."
    fake.answers[Review]["asks_confirmation"] = False
    assert "Shall I go ahead?" in prepare_cancellation(send, fake)["messages"][-1].text


def test_small_talk_cannot_claim_an_action(send, fake):
    fake.answers[Review]["unsupported_statements"] = ["I cancelled it."]
    assert send("ok", labels={"message_type": "small_talk"})["messages"][-1].text == NOTHING_CHANGED


def test_confirmed_refund_is_recorded_and_escalated(send, fake, cultpass_db):
    fake.tool_calls = [call("request_refund", reason="Charged twice")]
    assert send("Refund please", labels={"intent": "refund"})["outcome"] == "awaiting_customer"
    assert cultpass_db("select count(*) from refund_requests") == 0
    result = send("yes", labels=YES)
    assert result["outcome"] == "escalated"
    assert cultpass_db("select status from refund_requests") == "pending_approval"


# --- sessions and privacy ---

def test_session_memory_is_kept_per_thread(send, fake):
    send("My first question")
    send("And a follow-up")
    content = [c for schema, c in fake.asked if schema is Classification][-1]
    assert "My first question" in content
    send("Hello", thread="other")
    content = [c for schema, c in fake.asked if schema is Classification][-1]
    assert "My first question" not in content


def test_workflow_can_be_inspected_by_thread(send, fake):
    fake.tool_calls = [call("list_reservations")]
    send("What have I booked?", labels={"intent": "account_lookup"})
    history = list(send.graph.get_state_history({"configurable": {"thread_id": "t1"}}))
    assert len(history) > 5
    assert history[0].values["tool_results"][0]["tool"] == "list_reservations"
    assert [m.type for m in history[0].values["messages"]] == ["human", "ai"]


def test_public_channel_reveals_no_account_data(send, fake):
    result = send("When is my event?", channel="social", labels={"intent": "account_lookup"})
    assert result["messages"][-1].text == PRIVATE_MESSAGE
    send("Can I bring a guest?", thread="t2", channel="social")
    assert "get_customer_profile" not in [c for schema, c in fake.asked if schema is Reply][-1]


# --- bad input and failures ---

@pytest.mark.parametrize("text, customer", [("   ", "premium"), ("Hi", "nobody"), ("Hi", None)])
def test_bad_input_is_rejected_without_running_agents(send, fake, hub, text, customer):
    result = send(text, customer=customer)
    assert result["outcome"] == "rejected" and fake.asked == []
    assert hub("select count(*) from tickets") == [(0,)]


def test_ticket_of_another_customer_is_rejected(send):
    send("Hi")
    assert send("Hi", customer="basic")["outcome"] == "rejected"


def test_agent_failure_escalates(send, fake):
    fake.answers[ArticleGrade] = RuntimeError("LLM down")
    result = send("Question")
    assert result["outcome"] == "escalated" and "knowledge failed" in result["route_reason"]


def test_escalation_works_without_the_llm(send, fake):
    fake.answers = dict.fromkeys(fake.answers, RuntimeError("LLM down"))
    result = send("Question")
    assert result["outcome"] == "escalated"
    assert result["messages"][-1].text == FALLBACK_REPLY


def test_tools_unavailable_escalates(send, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CULTPASS_DB", tmp_path / "missing.db")
    assert send("What have I booked?")["outcome"] == "escalated"
