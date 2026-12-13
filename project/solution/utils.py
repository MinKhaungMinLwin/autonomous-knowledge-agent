# reset_udahub.py
import os
from sqlalchemy import create_engine, Engine
from sqlalchemy.orm import declarative_base, sessionmaker
from contextlib import contextmanager
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph


Base = declarative_base()

def reset_db(db_path: str, echo: bool = True):
    """Drops the existing udahub.db file and recreates all tables."""

    # Remove the file if it exists
    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"✅ Removed existing {db_path}")

    # Create a new engine and recreate tables
    engine = create_engine(f"sqlite:///{db_path}", echo=echo)
    Base.metadata.create_all(engine)
    print(f"✅ Recreated {db_path} with fresh schema")


@contextmanager
def get_session(engine: Engine):
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
        session.commit()
    except:
        session.rollback()
        raise
    finally:
        session.close()


def model_to_dict(instance):
    """Convert a SQLAlchemy model instance to a dictionary."""
    return {
        column.name: getattr(instance, column.name)
        for column in instance.__table__.columns
    }

def chat_interface(agent: CompiledStateGraph, ticket_id: str, customer_id: str = None, channel: str = "chat"):
    """Chat with the agent in a loop. Type "quit" to stop.

    ticket_id is the session: use the same one to continue a conversation. customer_id is the CultPass
    user ID, needed when the ticket is new.
    """
    config = {"configurable": {"thread_id": ticket_id}}
    while True:
        try:
            user_input = input("User: ")
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.strip().lower() in ["quit", "exit", "q"]:
            break
        print("User:", user_input)
        ticket = {"messages": [HumanMessage(content=user_input)], "channel": channel}
        if customer_id:
            ticket["customer_id"] = customer_id
        result = agent.invoke(input=ticket, config=config)
        print("Assistant:", result["messages"][-1].content)
    print("Assistant: Goodbye!")
