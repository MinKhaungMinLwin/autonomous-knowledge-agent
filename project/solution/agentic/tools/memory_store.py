"""Long-term memory: short facts about a customer that are kept across tickets.

There are two kinds. A `resolution` says what a ticket was about and how it ended (one per ticket).
A `preference` is something the customer said about what they like. Both are stored in the
`customer_memories` table with an embedding, so past issues can be recalled by meaning.
"""
import json
import uuid
from datetime import datetime

from sqlalchemy.orm import Session

from agentic import config
from agentic.tools.knowledge_search import get_embeddings, unit
from agentic.tools.ticket_store import session_scope
from data.models.udahub import CustomerMemory, User


def find_user_id(session: Session, customer_id: str) -> str:
    return session.query(User.user_id).filter_by(
        account_id=config.ACCOUNT_ID, external_user_id=customer_id
    ).scalar()


def load(session: Session, customer_id: str, kind: str) -> list[CustomerMemory]:
    """This customer's memories of one kind, newest first. Adds embeddings that are missing."""
    memories = (
        session.query(CustomerMemory)
        .filter_by(user_id=find_user_id(session, customer_id), kind=kind)
        .order_by(CustomerMemory.created_at.desc()).all()
    )
    missing = [m for m in memories if not m.embedding]
    if missing:
        for memory, vector in zip(missing, get_embeddings().embed_documents([m.content for m in missing])):
            memory.embedding = json.dumps(vector)
    return memories


def similarities(memories: list[CustomerMemory], vector: list[float]) -> list[float]:
    return (unit([json.loads(m.embedding) for m in memories]) @ unit(vector)).tolist() if memories else []


def view(memory: CustomerMemory) -> dict:
    return {
        "memory_id": memory.memory_id, "kind": memory.kind,
        "date": memory.created_at.date().isoformat(), "content": memory.content,
    }


def recall(customer_id: str, query: str, current_ticket: str | None = None) -> list[dict]:
    """The newest preferences, and the past issues most similar to the query."""
    with session_scope() as session:
        preferences = load(session, customer_id, "preference")[:config.RECALL_PREFERENCES]
        # The current ticket is already in the conversation.
        resolutions = [m for m in load(session, customer_id, "resolution") if m.ticket_id != current_ticket]
        related = []
        if resolutions:
            scores = similarities(resolutions, get_embeddings().embed_query(query))
            ranked = sorted(zip(scores, resolutions), key=lambda pair: -pair[0])
            related = [m for score, m in ranked if score >= config.MIN_MEMORY_SIMILARITY][:config.RECALL_RESOLUTIONS]
        return [view(m) for m in preferences + related]


def save_resolution(customer_id: str, ticket_id: str, content: str) -> None:
    """Store how a ticket ended, replacing an earlier note about the same ticket."""
    vector = get_embeddings().embed_query(content)
    with session_scope() as session:
        memory = session.query(CustomerMemory).filter_by(ticket_id=ticket_id, kind="resolution").first()
        if memory is None:
            memory = CustomerMemory(
                memory_id=str(uuid.uuid4()), user_id=find_user_id(session, customer_id),
                ticket_id=ticket_id, kind="resolution",
            )
            session.add(memory)
        memory.content, memory.embedding, memory.created_at = content, json.dumps(vector), datetime.now()


def save_preference(customer_id: str, ticket_id: str, content: str, replaces: list[str] = ()) -> None:
    """Store a preference. Outdated ones (`replaces`) and near-duplicates are removed."""
    vector = get_embeddings().embed_query(content)
    with session_scope() as session:
        existing = load(session, customer_id, "preference")
        for score, memory in zip(similarities(existing, vector), existing):
            if memory.memory_id in replaces or score >= config.SAME_MEMORY_SIMILARITY:
                session.delete(memory)
        session.add(CustomerMemory(
            memory_id=str(uuid.uuid4()), user_id=find_user_id(session, customer_id), ticket_id=ticket_id,
            kind="preference", content=content, embedding=json.dumps(vector), created_at=datetime.now(),
        ))
