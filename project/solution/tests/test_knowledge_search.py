import json
import os

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from agentic import config
from agentic.tools.knowledge_search import KnowledgeBase, get_embeddings
from data.models import udahub

ARTICLES = config.SOLUTION_DIR / "data/external/cultpass_articles.jsonl"


class KeywordEmbeddings(Embeddings):
    """Offline stand-in: one dimension per keyword, plus a small constant to avoid zero vectors.
    Articles are matched on their title line only, so the expected ranking is obvious."""
    keywords = ["refund", "login", "quota"]

    def embed_query(self, text):
        return [float(text.lower().count(word)) for word in self.keywords] + [0.1]

    def embed_documents(self, texts):
        return [self.embed_query(text.splitlines()[0]) for text in texts]


@pytest.fixture
def knowledge_db(tmp_path, monkeypatch):
    path = tmp_path / "udahub.db"
    monkeypatch.setattr(config, "UDAHUB_DB", path)
    engine = create_engine(f"sqlite:///{path}")
    udahub.Base.metadata.create_all(engine)
    with Session(engine) as session, session.begin():
        for account in ("cultpass", "other", "empty"):
            session.add(udahub.Account(account_id=account, account_name=account))
        for i, line in enumerate(ARTICLES.read_text(encoding="utf-8").splitlines()):
            session.add(udahub.Knowledge(article_id=str(i), account_id="cultpass", **json.loads(line)))
        session.add(udahub.Knowledge(article_id="x", account_id="other", title="Refund secrets", content="refund refund"))
    engine.dispose()


def test_best_article_first_with_scores(knowledge_db):
    results = KnowledgeBase("cultpass", KeywordEmbeddings()).search("refund")
    assert results[0].title == "Refund Requests and Eligibility"
    scores = [a.score for a in results]
    assert scores == sorted(scores, reverse=True)
    assert len(results) <= config.TOP_K and min(scores) >= config.MIN_SIMILARITY


def test_other_accounts_are_never_searched(knowledge_db):
    results = KnowledgeBase("cultpass", KeywordEmbeddings()).search("refund", k=50, min_similarity=-1)
    assert len(results) == 19
    assert "Refund secrets" not in {a.title for a in results}


def test_nothing_relevant_or_empty_query(knowledge_db):
    knowledge_base = KnowledgeBase("cultpass", KeywordEmbeddings())
    assert knowledge_base.search("refund", min_similarity=1.1) == []
    assert knowledge_base.search("   ") == []


def test_account_without_articles(knowledge_db):
    with pytest.raises(ValueError):
        KnowledgeBase("empty", KeywordEmbeddings())


@pytest.mark.live
@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
def test_real_embeddings_find_the_right_article(knowledge_db):
    knowledge_base = KnowledgeBase("cultpass", get_embeddings())
    expected = {
        "can't log in": "How to Handle Login Issues?",
        "I was charged twice": "Understanding Your Charges and Invoices",
        "app keeps crashing": "App Crashes, Freezes or Won't Load",
        "can I bring my girlfriend": "Guests and Sharing Your CultPass",
        "do unused events carry over to next month": "Monthly Experience Quota and Rollover",
        "find me something to do in Rio": "Finding Events and Sold-Out Experiences",
    }
    for question, title in expected.items():
        assert knowledge_base.search(question)[0].title == title, question
    for question in ("who won the world cup", "write me a python script", "corporate plans for our Tokyo office"):
        assert knowledge_base.search(question) == [], question
