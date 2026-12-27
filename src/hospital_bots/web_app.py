"""Streamlit chat UI for the LangChain-backed hospital agents."""

from __future__ import annotations

import os
import sqlite3
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_core.exceptions import LangChainException
from openai import OpenAIError
from pinecone.exceptions import PineconeException

from hospital_bots.agent_tools import build_admin_tools, build_doctor_tools
from hospital_bots.agents import (
    ADMIN_SYSTEM_PROMPT,
    DEFAULT_CHAT_MODEL,
    DOCTOR_SYSTEM_PROMPT,
)
from hospital_bots.costs import aggregate_chat_usage, estimate_cost
from hospital_bots.ingest_vectors import IngestionError, _load_environment_file
from hospital_bots.langchain_runtime import build_langchain_agent
from hospital_bots.structured_tools import HospitalDataTools
from hospital_bots.vector_search import PineconeVectorSearch


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _database_path() -> str:
    return os.getenv(
        "HOSPITAL_BOTS_DB_PATH",
        str(_project_root() / "data" / "hospital_bots.sqlite3"),
    )


@st.cache_resource(show_spinner=False)
def _admin_graph(database_path: str, model: str) -> Any:
    data_tools = HospitalDataTools(database_path)
    return build_langchain_agent(
        registry=build_admin_tools(data_tools),
        system_prompt=ADMIN_SYSTEM_PROMPT,
        model=model,
        name="HospitalAdminAgent",
    )


@st.cache_resource(show_spinner=False)
def _doctor_graph(database_path: str, model: str) -> tuple[Any, PineconeVectorSearch]:
    data_tools = HospitalDataTools(database_path)
    vector_search = PineconeVectorSearch()
    graph = build_langchain_agent(
        registry=build_doctor_tools(data_tools, vector_search),
        system_prompt=DOCTOR_SYSTEM_PROMPT,
        model=model,
        name="HospitalDoctorAgent",
    )
    return graph, vector_search


def _message_text(message: Any) -> str:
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


def _tools_used(messages: list[Any]) -> list[str]:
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


def _format_cost(value: str | None) -> str:
    return f"${Decimal(value):.6f}" if value is not None else "Not available"


def _configure_langsmith() -> bool:
    if os.getenv("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", "hospital-bots-poc")
    return (
        bool(os.getenv("LANGSMITH_API_KEY"))
        and os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    )


def _render_turn(turn: dict[str, Any]) -> None:
    if turn["role"] == "user":
        with st.chat_message("user"):
            st.markdown(turn["content"])
        return

    with st.chat_message("assistant"):
        st.markdown(turn["content"])
        tools = turn["tools"]
        st.caption(
            "Tools: "
            + (", ".join(tools) if tools else "none")
            + f" · Estimated API cost: {_format_cost(turn['total_usd'])}"
        )
        with st.expander("Token and cost details"):
            usage = turn["usage"]
            st.caption(
                "Chat tokens: "
                f"{usage['chat_input_tokens']} input / "
                f"{usage['chat_output_tokens']} output across "
                f"{usage['chat_model_calls']} model call(s)"
            )
            if usage["embedding_queries"]:
                st.caption(
                    f"Embedding queries: {usage['embedding_queries']}; "
                    f"tokens: {usage['embedding_tokens'] or 'unavailable'}"
                )
            st.markdown(f"**Estimated API cost:** {_format_cost(turn['total_usd'])}")
            st.caption(
                f"Chat: {_format_cost(turn['chat_usd'])} · "
                f"Embeddings: {_format_cost(turn['embedding_usd'])}. "
                "Estimate excludes Pinecone hosting and query charges."
            )


def main() -> None:
    st.set_page_config(
        page_title="Hospital Bots",
        page_icon=":hospital:",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    try:
        _load_environment_file()
    except IngestionError as error:
        st.error(f"Configuration error: {error}")
        st.stop()

    tracing_enabled = _configure_langsmith()
    st.markdown(
        """
        <style>
        .block-container {max-width: 960px; padding-top: 2rem; padding-bottom: 3rem;}
        [data-testid="stAppViewContainer"] {background: #f7f9fc;}
        [data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e8edf3;}
        [data-testid="stChatMessage"] {border: 1px solid #e8edf3; border-radius: 14px;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Hospital Bots")
    st.caption(
        "A focused assistant for hospital administration and synthetic clinical records."
    )
    st.info(
        "Prototype only: this project uses synthetic data and is not for clinical "
        "decision-making. Do not enter real patient information."
    )

    st.session_state.setdefault("conversation_id", uuid.uuid4().hex)
    st.session_state.setdefault("agent_messages", {"admin": [], "doctor": []})
    st.session_state.setdefault("turn_history", {"admin": [], "doctor": []})

    with st.sidebar:
        st.subheader("Your workspace")
        selected_agent = st.selectbox(
            "Choose an agent",
            options=("doctor", "admin"),
            format_func=lambda value: (
                "HospitalDoctorAgent" if value == "doctor" else "HospitalAdminAgent"
            ),
        )
        model = os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
        st.caption(f"Chat model: `{model}`")
        if tracing_enabled:
            st.success(
                "LangSmith tracing is on. Inputs, outputs, and tool results are "
                "sent to the configured LangSmith project."
            )
        else:
            st.caption(
                "LangSmith tracing is off. Set LANGSMITH_API_KEY and "
                "LANGSMITH_TRACING=true to enable it."
            )
        if st.button("Clear this agent's chat", use_container_width=True):
            st.session_state.agent_messages[selected_agent] = []
            st.session_state.turn_history[selected_agent] = []
            st.rerun()

    database_path = _database_path()
    if not Path(database_path).is_file():
        st.error(
            f"SQLite database not found at `{database_path}`. "
            "Run `hospital-bots-load-data` before starting a chat."
        )
        st.stop()

    for turn in st.session_state.turn_history[selected_agent]:
        _render_turn(turn)

    prompt = st.chat_input("Ask a question about the dataset")
    if not prompt or not prompt.strip():
        return

    prompt = prompt.strip()
    model_messages = st.session_state.agent_messages[selected_agent]
    if selected_agent == "doctor":
        graph, vector_search = _doctor_graph(database_path, model)
        vector_search.reset_usage()
    else:
        graph = _admin_graph(database_path, model)
        vector_search = None

    config = {
        "run_name": (
            "HospitalDoctorAgent" if selected_agent == "doctor"
            else "HospitalAdminAgent"
        ),
        "tags": ["hospital-bots", selected_agent],
        "metadata": {
            "agent": selected_agent,
            "conversation_id": st.session_state.conversation_id,
            "model": model,
        },
    }

    try:
        result = graph.invoke(
            {"messages": [*model_messages, {"role": "user", "content": prompt}]},
            config=config,
        )
        all_messages = result["messages"]
        new_messages = all_messages[len(model_messages):]
        final_message = next(
            (
                message
                for message in reversed(new_messages)
                if getattr(message, "type", None) == "ai"
                and not getattr(message, "tool_calls", [])
            ),
            None,
        )
        if final_message is None:
            raise RuntimeError("The agent completed without returning an answer.")

        answer = _message_text(final_message)
        chat_usage = aggregate_chat_usage(new_messages)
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
            chat_usage=chat_usage,
            embedding_model=embedding_model,
            embedding_queries=vector_usage["embedding_queries"] or 0,
            embedding_tokens=vector_usage["embedding_tokens"],
        )

        st.session_state.agent_messages[selected_agent] = all_messages
        st.session_state.turn_history[selected_agent].extend(
            [
                {"role": "user", "content": prompt},
                {
                    "role": "assistant",
                    "content": answer,
                    "tools": _tools_used(new_messages),
                    "usage": {
                        "chat_input_tokens": chat_usage.input_tokens,
                        "chat_output_tokens": chat_usage.output_tokens,
                        "chat_model_calls": chat_usage.model_calls,
                        "embedding_queries": vector_usage["embedding_queries"],
                        "embedding_tokens": vector_usage["embedding_tokens"],
                    },
                    "chat_usd": (
                        str(cost.chat_usd) if cost.chat_usd is not None else None
                    ),
                    "embedding_usd": (
                        str(cost.embedding_usd)
                        if cost.embedding_usd is not None
                        else None
                    ),
                    "total_usd": (
                        str(cost.total_usd) if cost.total_usd is not None else None
                    ),
                },
            ]
        )
        st.rerun()
    except (
        IngestionError,
        LangChainException,
        OpenAIError,
        PineconeException,
        ValueError,
        RuntimeError,
        FileNotFoundError,
        sqlite3.Error,
    ) as error:
        st.error(f"Agent request failed: {error}")


if __name__ == "__main__":
    main()
