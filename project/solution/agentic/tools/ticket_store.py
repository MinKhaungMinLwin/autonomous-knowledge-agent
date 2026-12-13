"""Reads and writes tickets in udahub.db."""
import uuid
from contextlib import contextmanager
from datetime import datetime

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from agentic import config
from data.models.udahub import RoleEnum, Ticket, TicketMessage, TicketMetadata, User


class TicketError(Exception):
    """The ticket cannot be opened. The message is safe to show to the customer."""


@contextmanager
def session_scope():
    if not config.UDAHUB_DB.exists():
        raise FileNotFoundError("udahub.db was not found. Run 02_core_db_setup.ipynb.")
    engine = create_engine(f"sqlite:///{config.UDAHUB_DB}")
    try:
        with Session(engine) as session, session.begin():
            yield session
    finally:
        engine.dispose()


def open_ticket(ticket_id: str, customer_id: str | None, channel: str, opened_at: datetime | None) -> dict:
    """Find the ticket, or create it for a known customer."""
    with session_scope() as session:
        ticket = session.get(Ticket, ticket_id)
        if ticket is not None:
            if customer_id and ticket.user.external_user_id != customer_id:
                raise TicketError("This ticket belongs to a different customer.")
        else:
            if not customer_id:
                raise TicketError("A customer ID is needed to open a new ticket.")
            user = session.query(User).filter_by(
                account_id=config.ACCOUNT_ID, external_user_id=customer_id
            ).first()
            if user is None:
                raise TicketError("I couldn't find a customer with this ID.")
            ticket = Ticket(
                ticket_id=ticket_id, account_id=config.ACCOUNT_ID, user=user,
                channel=channel, created_at=opened_at or datetime.now(),
            )
            session.add(ticket)
            session.add(TicketMetadata(ticket_id=ticket_id, status="open"))
            session.flush()
        return {
            "customer_id": ticket.user.external_user_id,
            "channel": ticket.channel or channel,
            "opened_at": ticket.created_at.isoformat(),
        }


def earlier_tickets(customer_id: str, exclude: str | None = None, limit: int = 5) -> list[dict]:
    """A returning customer's earlier tickets with their conversations, newest first."""
    with session_scope() as session:
        tickets = (
            session.query(Ticket).join(User)
            .filter(User.account_id == config.ACCOUNT_ID, User.external_user_id == customer_id, Ticket.ticket_id != (exclude or ""))
            .order_by(Ticket.created_at.desc()).limit(limit)
        )
        return [{
            "ticket_id": t.ticket_id,
            "date": t.created_at.date().isoformat(),
            "channel": t.channel,
            "issue": t.ticket_metadata.main_issue_type if t.ticket_metadata else None,
            "status": t.ticket_metadata.status if t.ticket_metadata else None,
            "messages": [
                {"role": m.role.name, "content": m.content}
                for m in sorted(t.messages, key=lambda m: m.created_at) if m.role != RoleEnum.system
            ],
        } for t in tickets]


def add_message(ticket_id: str, role: str, content: str) -> None:
    with session_scope() as session:
        last = (
            session.query(TicketMessage).filter_by(ticket_id=ticket_id)
            .order_by(TicketMessage.created_at.desc()).first()
        )
        # A ticket received from another platform already contains its first message.
        if role == "user" and last and last.role == RoleEnum.user and last.content == content:
            return
        session.add(TicketMessage(
            message_id=str(uuid.uuid4()), ticket_id=ticket_id,
            role=RoleEnum(role), content=content, created_at=datetime.now(),
        ))


def update_ticket(ticket_id: str, status: str, issue_type: str | None, tags: list[str]) -> str:
    """Update the ticket and return its final status. An escalated ticket stays with the human team."""
    with session_scope() as session:
        metadata = session.get(TicketMetadata, ticket_id)
        if metadata is None:
            metadata = TicketMetadata(ticket_id=ticket_id, status="open")
            session.add(metadata)
        if metadata.status != "escalated":
            metadata.status = status
        if issue_type:
            metadata.main_issue_type = issue_type
            existing = [tag.strip() for tag in (metadata.tags or "").split(",") if tag.strip()]
            metadata.tags = ", ".join(dict.fromkeys(existing + tags))
        return metadata.status
