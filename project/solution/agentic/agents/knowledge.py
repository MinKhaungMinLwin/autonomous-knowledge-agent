"""Knowledge agent: finds articles and judges how well they cover the question."""
from typing import Literal

from pydantic import BaseModel, Field

from agentic import config, llm
from agentic.agents.common import UNTRUSTED, agent, last_message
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


QUESTION_TASK = "- The customer wants an explanation, so the answer itself must be in the articles."
ACCOUNT_TASK = (
    "- The customer wants support to do or look up something. Another agent will do that with live data. Judge only "
    "whether an article covers this type of task: grade full if one describes how it works or which rules apply, "
    "even though it cannot contain this customer's data or specific events."
)

INSTRUCTIONS = f"""You check whether knowledge base articles cover a CultPass customer's question.

- Judge the specific question, not the general topic. If the question is about something the articles never \
mention, the grade is weakly or none, even if the topic is related.
{{task}}

{UNTRUSTED}"""


@agent("knowledge")
def knowledge(state: TicketState) -> dict:
    query = state["classification"]["search_query"]
    task = QUESTION_TASK if state["classification"]["intent"] == "information" else ACCOUNT_TASK
    found = get_knowledge_base().search(query)
    if not found:
        return {"articles": [], "coverage": 0.0}

    listing = "\n\n".join(f"[{i}] {a.title}\n{a.content}" for i, a in enumerate(found, start=1))
    grade = llm.ask(ArticleGrade, INSTRUCTIONS.format(task=task), (
        f"Customer message: {last_message(state)}\nStandalone question: {query}\n\nArticles:\n{listing}"
    ))
    useful = [found[i - 1] for i in dict.fromkeys(grade.useful_articles) if 1 <= i <= len(found)]
    return {
        "articles": [{"title": a.title, "content": a.content, "score": a.score} for a in useful],
        "coverage": config.COVERAGE_GRADES[grade.coverage] if useful else 0.0,
    }
