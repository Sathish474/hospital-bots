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

from hospital_bots.agents import DEFAULT_CHAT_MODEL
from hospital_bots.chat_runtime import (
    build_receptionist_graph,
    configure_langsmith,
)
from hospital_bots.ingest_vectors import IngestionError, _load_environment_file


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _database_path() -> str:
    return os.getenv(
        "HOSPITAL_BOTS_DB_PATH",
        str(_project_root() / "data" / "hospital_bots.sqlite3"),
    )


@st.cache_resource(show_spinner=False)
def _receptionist_graph(database_path: str, model: str) -> Any:
    return build_receptionist_graph(database_path, model)


def _format_cost(value: str | None) -> str:
    return f"${Decimal(value):.6f}" if value is not None else "Not available"


def _render_turn(turn: dict[str, Any]) -> None:
    if turn["role"] == "user":
        with st.chat_message("user"):
            st.markdown(turn["content"])
        return

    with st.chat_message("assistant"):
        st.markdown(turn["content"])
        tools = turn["tools"]
        agent = turn.get("agent")
        route_label = {
            "admin": "Administrator",
            "doctor": "Doctor",
            "receptionist": "Receptionist",
        }.get(agent)
        st.caption(
            (f"Routed to {route_label} · " if route_label else "")
            + "Tools: "
            + (", ".join(tools) if tools else "none")
            + f" · Estimated API cost: {_format_cost(turn['total_usd'])}"
        )
        if turn.get("route_reason"):
            st.caption(f"Routing: {turn['route_reason']}")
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

    tracing_enabled = configure_langsmith()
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
    st.session_state.setdefault("messages_by_agent", {"admin": [], "doctor": []})
    if "conversation_turns" not in st.session_state:
        legacy_history = st.session_state.get("turn_history", {})
        st.session_state.conversation_turns = [
            turn
            for mode in ("admin", "doctor")
            for turn in legacy_history.get(mode, [])
        ] if isinstance(legacy_history, dict) else []

    with st.sidebar:
        st.subheader("Your workspace")
        selected_agent = st.selectbox(
            "Routing mode",
            options=("auto", "doctor", "admin"),
            format_func=lambda value: (
                {
                    "auto": "Receptionist (automatic)",
                    "doctor": "HospitalDoctorAgent",
                    "admin": "HospitalAdminAgent",
                }[value]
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
        if st.button("Clear this chat", use_container_width=True):
            st.session_state.messages_by_agent = {"admin": [], "doctor": []}
            st.session_state.conversation_turns = []
            st.rerun()

    database_path = _database_path()
    if not Path(database_path).is_file():
        st.error(
            f"SQLite database not found at `{database_path}`. "
            "Run `hospital-bots-load-data` before starting a chat."
        )
        st.stop()

    for turn in st.session_state.conversation_turns:
        _render_turn(turn)

    prompt = st.chat_input("Ask a question about the dataset")
    if not prompt or not prompt.strip():
        return

    prompt = prompt.strip()
    try:
        graph = _receptionist_graph(database_path, model)
        result = graph.invoke(
            {
                "route_mode": selected_agent,
                "messages_by_agent": dict(st.session_state.messages_by_agent),
                "conversation_context": st.session_state.conversation_turns[-12:],
                "prompt": prompt,
                "conversation_id": st.session_state.conversation_id,
            },
            config={
                "run_name": "HospitalReceptionist",
                "tags": ["hospital-bots", "receptionist", selected_agent],
                "metadata": {
                    "conversation_id": st.session_state.conversation_id,
                    "route_mode": selected_agent,
                    "model": model,
                },
            },
        )

        st.session_state.messages_by_agent = result.get(
            "messages_by_agent",
            st.session_state.messages_by_agent,
        )
        st.session_state.conversation_turns.extend(
            [{"role": "user", "content": prompt}, result["turn"].assistant_record()]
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
