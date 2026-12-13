"""The only place that calls the chat model. Tests replace these two functions with a fake."""
from functools import lru_cache
from typing import TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from agentic import config

Schema = TypeVar("Schema", bound=BaseModel)


@lru_cache(maxsize=1)
def get_model() -> ChatOpenAI:
    return ChatOpenAI(model=config.CHAT_MODEL, temperature=0, timeout=60, max_retries=2)


def ask(schema: type[Schema], instructions: str, content: str) -> Schema:
    """Ask for an answer in the shape of a Pydantic model."""
    answer = get_model().with_structured_output(schema).invoke(
        [SystemMessage(instructions), HumanMessage(content)]
    )
    if answer is None:
        raise ValueError("The model returned no structured answer.")
    return answer


def ask_with_tools(messages: list[BaseMessage], tools: list[dict]) -> AIMessage:
    """Ask for the next step, which may be one or more tool calls."""
    return get_model().bind_tools(tools).invoke(messages)
