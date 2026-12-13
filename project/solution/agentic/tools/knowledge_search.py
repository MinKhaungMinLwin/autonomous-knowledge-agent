"""Semantic search over the knowledge base (the retrieval half of RAG).

Articles are read from udahub.db for one account, embedded once per process, and compared with the
query by cosine similarity. They are short, so each article is one document and is not split.
The account's own name is left out of the comparison: it appears everywhere, so it says nothing about
the topic, yet it pulls results towards articles that have it in the title.
"""
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from agentic import config
from data.models.udahub import Knowledge


@dataclass(frozen=True)
class Article:
    article_id: str
    title: str
    content: str
    tags: str
    score: float = 0.0


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    return OpenAIEmbeddings(model=config.EMBEDDING_MODEL)


def unit(vectors) -> np.ndarray:
    """Scale vectors to length 1, so that a dot product is the cosine similarity."""
    array = np.asarray(vectors, dtype=float)
    return array / np.linalg.norm(array, axis=-1, keepdims=True)


class KnowledgeBase:
    def __init__(self, account_id: str, embeddings: Embeddings):
        if not config.UDAHUB_DB.exists():
            raise FileNotFoundError("udahub.db was not found. Run 02_core_db_setup.ipynb.")
        engine = create_engine(f"sqlite:///{config.UDAHUB_DB}")
        with Session(engine) as session:
            self.articles = [
                Article(row.article_id, row.title, row.content, row.tags or "")
                for row in session.query(Knowledge).filter_by(account_id=account_id)
            ]
        engine.dispose()
        if not self.articles:
            raise ValueError(f"Account {account_id!r} has no knowledge base articles.")
        self._name = re.compile(re.escape(account_id), re.IGNORECASE)
        self._embeddings = embeddings
        self._vectors = unit(embeddings.embed_documents(
            [self._without_name(f"{a.title}\nTags: {a.tags}\n\n{a.content}") for a in self.articles]
        ))

    def _without_name(self, text: str) -> str:
        return self._name.sub("", text)

    def search(self, query: str, k: int = config.TOP_K, min_similarity: float = config.MIN_SIMILARITY) -> list[Article]:
        """Return up to k articles, best first. An empty list means nothing relevant was found."""
        query = self._without_name(query).strip()
        if not query:
            return []
        scores = self._vectors @ unit(self._embeddings.embed_query(query))
        best = np.argsort(-scores)[:k]
        return [
            Article(a.article_id, a.title, a.content, a.tags, round(float(scores[i]), 3))
            for i in best if scores[i] >= min_similarity
            for a in [self.articles[i]]
        ]


@lru_cache(maxsize=8)
def get_knowledge_base(account_id: str = config.ACCOUNT_ID) -> KnowledgeBase:
    return KnowledgeBase(account_id, get_embeddings())
