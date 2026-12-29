"""Shared agent and turn helpers for the local web interfaces."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

from hospital_bots.agent_tools import build_admin_tools, build_doctor_tools
from hospital_bots.agents import (
    ADMIN_SYSTEM_PROMPT,
    DEFAULT_CHAT_MODEL,
    DOCTOR_SYSTEM_PROMPT,
)
from hospital_bots.costs import ChatUsage, CostEstimate, aggregate_chat_usage, estimate_cost
from hospital_bots.langchain_runtime import build_langchain_agent
from hospital_bots.structured_tools import HospitalDataTools
from hospital_bots.vector_search import PineconeVectorSearch


def message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return str(content)


def tools_used(messages: Sequence[Any]) -> list[str]:
    names: list[str] = []
    for message in messages:
        for tool_call in getattr(message, "tool_calls", []) or []:
            name = tool_call.get("name")
            if name and name not in names:
                names.append(name)
        name = getattr(message, "name", None)
        if getattr(message, "type", None) == "tool" and name and name not in names:
            names.append(name)
    return names


def configure_langsmith() -> bool:
    if os.getenv("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault(
            "LANGSMITH_ENDPOINT",
            "https://aws.api.smith.langchain.com",
        )
        os.environ.setdefault("LANGSMITH_PROJECT", "hospital-bots-poc")
    return (
        bool(os.getenv("LANGSMITH_API_KEY"))
        and os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    )


def build_admin_graph(database_path: str, model: str | None = None) -> Any:
    selected_model = model or os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    data_tools = HospitalDataTools(database_path)
    return build_langchain_agent(
        registry=build_admin_tools(data_tools),
        system_prompt=ADMIN_SYSTEM_PROMPT,
        model=selected_model,
        name="HospitalAdminAgent",
    )


def build_doctor_graph(
    database_path: str,
    model: str | None = None,
) -> tuple[Any, PineconeVectorSearch]:
    selected_model = model or os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    data_tools = HospitalDataTools(database_path)
    vector_search = PineconeVectorSearch()
    graph = build_langchain_agent(
        registry=build_doctor_tools(data_tools, vector_search),
        system_prompt=DOCTOR_SYSTEM_PROMPT,
        model=selected_model,
        name="HospitalDoctorAgent",
    )
    return graph, vector_search


@dataclass(frozen=True)
class ChatTurn:
    answer: str
    all_messages: list[Any]
    appended_messages: list[Any]
    tools: list[str]
    usage: ChatUsage
    embedding_queries: int
    embedding_tokens: int | None
    cost: CostEstimate
    agent_id: str | None = None
    route_reason: str | None = None

    def assistant_record(self) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": self.answer,
            "agent": self.agent_id,
            "route_reason": self.route_reason,
            "tools": self.tools,
            "usage": {
                "chat_input_tokens": self.usage.input_tokens,
                "chat_output_tokens": self.usage.output_tokens,
                "chat_model_calls": self.usage.model_calls,
                "embedding_queries": self.embedding_queries,
                "embedding_tokens": self.embedding_tokens,
            },
            "chat_usd": (
                str(self.cost.chat_usd) if self.cost.chat_usd is not None else None
            ),
            "embedding_usd": (
                str(self.cost.embedding_usd)
                if self.cost.embedding_usd is not None
                else None
            ),
            "total_usd": (
                str(self.cost.total_usd) if self.cost.total_usd is not None else None
            ),
        }


def run_agent_turn(
    graph: Any,
    model_messages: list[Any],
    prompt: str,
    model: str,
    agent_id: str,
    conversation_id: str,
    vector_search: PineconeVectorSearch | None = None,
    additional_usage_messages: Sequence[Any] = (),
    route_reason: str | None = None,
) -> ChatTurn:
    if vector_search is not None:
        vector_search.reset_usage()

    result = graph.invoke(
        {"messages": [*model_messages, {"role": "user", "content": prompt}]},
        config={
            "run_name": (
                "HospitalDoctorAgent" if agent_id == "doctor" else "HospitalAdminAgent"
            ),
            "tags": ["hospital-bots", agent_id],
            "metadata": {
                "agent": agent_id,
                "conversation_id": conversation_id,
                "model": model,
                "route_reason": route_reason,
            },
        },
    )
    all_messages = result["messages"]
    appended_messages = all_messages[len(model_messages):]
    final_message = next(
        (
            message
            for message in reversed(appended_messages)
            if getattr(message, "type", None) == "ai"
            and not getattr(message, "tool_calls", [])
        ),
        None,
    )
    if final_message is None:
        raise RuntimeError("The agent completed without returning an answer.")

    usage = aggregate_chat_usage([*additional_usage_messages, *appended_messages])
    vector_usage = (
        vector_search.usage_snapshot()
        if vector_search is not None
        else {"embedding_queries": 0, "embedding_tokens": 0}
    )
    embedding_model = (
        vector_search.embedding_model
        if vector_search is not None
        else os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    cost = estimate_cost(
        chat_model=model,
        chat_usage=usage,
        embedding_model=embedding_model,
        embedding_queries=vector_usage["embedding_queries"] or 0,
        embedding_tokens=vector_usage["embedding_tokens"],
    )
    return ChatTurn(
        answer=message_text(final_message),
        all_messages=all_messages,
        appended_messages=appended_messages,
        tools=tools_used(appended_messages),
        usage=usage,
        embedding_queries=vector_usage["embedding_queries"] or 0,
        embedding_tokens=vector_usage["embedding_tokens"],
        cost=cost,
        agent_id=agent_id,
        route_reason=route_reason,
    )


def build_receptionist_graph(
    database_path: str,
    model: str | None = None,
) -> Any:
    """Build the router and specialist graph; initialize doctor resources on demand."""
    from hospital_bots.receptionist import build_receptionist_graph as build_graph

    selected_model = model or os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    admin_graph = build_admin_graph(database_path, selected_model)
    doctor_lock = threading.Lock()
    doctor_resources: list[tuple[Any, PineconeVectorSearch] | None] = [None]

    def get_doctor_resources() -> tuple[Any, PineconeVectorSearch]:
        resources = doctor_resources[0]
        if resources is None:
            resources = build_doctor_graph(database_path, selected_model)
            doctor_resources[0] = resources
        return resources

    return build_graph(
        admin_graph=admin_graph,
        doctor_resources=get_doctor_resources,
        model=selected_model,
        doctor_lock=doctor_lock,
    )
