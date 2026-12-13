"""Knowledge agent: finds articles and judges how well they cover the question."""
from typing import Literal

from pydantic import BaseModel, Field

from agentic import config, llm
from agentic.agents.common import UNTRUSTED, agent, last_message
from agentic.logbook import record
from agentic.state import TicketState
from agentic.tools.knowledge_search import get_knowledge_base


class ArticleGrade(BaseModel):
    reasoning: str = Field(description="One sentence: what is asked, and what the articles say about exactly that.")
    useful_articles: list[int] = Field(description="Numbers of the articles that help. Empty if none do.")
    coverage: Literal["full", "mostly", "partly", "weakly", "none"] = Field(
        description="full: the articles answer the question. mostly: they answer it apart from a minor detail. "
        "partly: they answer an important part but leave another open. "
        "weakly: same general topic, but the specific question is not answered. none: unrelated."
    )


# Looking for events is always the same task, whatever the city or type of event.
FIXED_QUERIES = {"find_events": "How to find upcoming events"}

QUESTION_TASK = "- The customer wants an explanation, so the answer itself must be in the articles."
ACCOUNT_TASK = (
    "- Another agent will carry out this task with live data. Judge only whether an article covers this type of task. "
    "Grade full if one describes how it works or which rules apply. Articles never contain the customer's own data or "
    "a list of events, so do not mark those as missing."
)

INSTRUCTIONS = f"""You check whether knowledge base articles cover a CultPass customer's question.

- Judge the specific question, not the general topic. If the question is about something the articles never \
mention, the grade is weakly or none, even if the topic is related.
{{task}}

{UNTRUSTED}"""


@agent("knowledge")
def knowledge(state: TicketState) -> dict:
    query = FIXED_QUERIES.get(state["classification"]["intent"], state["classification"]["search_query"])
    is_question = state["classification"]["intent"] == "information"
    task = QUESTION_TASK if is_question else ACCOUNT_TASK
    # Names of cities or events in the message would only distract from judging the type of task.
    subject = f"Customer message: {last_message(state)}\nStandalone question: {query}" if is_question else f"Task: {query}"
    found = get_knowledge_base().search(query)
    if not found:
        record(state["ticket_id"], "knowledge_retrieved", "knowledge", query=query, found=[], used=[], coverage=0.0)
        return {"articles": [], "coverage": 0.0}

    listing = "\n\n".join(f"[{i}] {a.title}\n{a.content}" for i, a in enumerate(found, start=1))
    grade = llm.ask(ArticleGrade, INSTRUCTIONS.format(task=task), (
        f"{subject}\n\nArticles:\n{listing}"
    ))
    useful = [found[i - 1] for i in dict.fromkeys(grade.useful_articles) if 1 <= i <= len(found)]
    coverage = config.COVERAGE_GRADES[grade.coverage] if useful else 0.0
    record(
        state["ticket_id"], "knowledge_retrieved", "knowledge", query=query, coverage=coverage, reasoning=grade.reasoning,
        found=[{"title": a.title, "score": a.score} for a in found], used=[a.title for a in useful],
    )
    return {
        "articles": [{"title": a.title, "content": a.content, "score": a.score} for a in useful],
        "coverage": coverage,
    }
