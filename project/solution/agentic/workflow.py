"""Builds the UDA-Hub graph. The design is described in agentic/design/architecture.md."""
import sqlite3
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentic import config
from agentic.agents.classifier import classifier
from agentic.agents.escalation import escalation
from agentic.agents.knowledge import knowledge
from agentic.agents.operations import operations
from agentic.agents.resolver import resolver
from agentic.agents.session import finalize, intake
from agentic.agents.supervisor import supervisor
from agentic.state import TicketState

SPECIALISTS = {
    "classifier": classifier,
    "knowledge": knowledge,
    "operations": operations,
    "resolver": resolver,
}


def build_graph(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    graph = StateGraph(TicketState)
    graph.add_node("intake", intake)
    graph.add_node("supervisor", supervisor)
    graph.add_node("escalation", escalation)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake",
        lambda state: "rejected" if state["outcome"] == "rejected" else "accepted",
        {"rejected": END, "accepted": "supervisor"},
    )
    # Every specialist reports back to the Supervisor, which picks the next step.
    for name, node in SPECIALISTS.items():
        graph.add_node(name, node)
        graph.add_edge(name, "supervisor")
    graph.add_conditional_edges(
        "supervisor", lambda state: state["next_step"], [*SPECIALISTS, "escalation", "finalize"]
    )
    graph.add_edge("escalation", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: str = config.CHECKPOINT_DB) -> SqliteSaver:
    """Short-term memory: the state of each thread_id, kept on disk."""
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


orchestrator = build_graph(sqlite_checkpointer())
