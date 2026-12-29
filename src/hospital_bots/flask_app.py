"""Local Flask web app for chatting with the hospital agents."""

from __future__ import annotations

import argparse
import os
import secrets
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, session
from langchain_core.exceptions import LangChainException
from openai import OpenAIError
from pinecone.exceptions import PineconeException

from hospital_bots.agents import DEFAULT_CHAT_MODEL
from hospital_bots.chat_runtime import (
    build_receptionist_graph,
    configure_langsmith,
)
from hospital_bots.ingest_vectors import IngestionError, _load_environment_file

MAX_PROMPT_LENGTH = 4000
_graph_lock = threading.Lock()
_conversation_lock = threading.Lock()
_conversations: dict[str, "Conversation"] = {}
_receptionist_graphs: dict[tuple[str, str], Any] = {}


@dataclass
class Conversation:
    messages_by_agent: dict[str, list[Any]] = field(
        default_factory=lambda: {"admin": [], "doctor": []}
    )
    turns: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _database_path() -> str:
    return os.getenv(
        "HOSPITAL_BOTS_DB_PATH",
        str(_project_root() / "data" / "hospital_bots.sqlite3"),
    )


def _conversation() -> Conversation:
    conversation_id = session.get("conversation_id")
    if not conversation_id:
        conversation_id = secrets.token_urlsafe(32)
        session["conversation_id"] = conversation_id
    with _conversation_lock:
        return _conversations.setdefault(conversation_id, Conversation())


def _receptionist_graph(database_path: str, model: str) -> Any:
    key = (database_path, model)
    with _graph_lock:
        graph = _receptionist_graphs.get(key)
        if graph is None:
            graph = build_receptionist_graph(database_path, model)
            _receptionist_graphs[key] = graph
        return graph


def create_app(config: dict[str, Any] | None = None) -> Flask:
    _load_environment_file()
    configure_langsmith()

    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.update(
        SECRET_KEY=os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_CONTENT_LENGTH=64 * 1024,
    )
    if config:
        app.config.update(config)

    @app.get("/")
    def home() -> str:
        return render_template("index.html")

    @app.get("/api/config")
    def api_config() -> Any:
        return jsonify(
            {
                "model": os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL),
                "langsmith_tracing": configure_langsmith(),
                "agents": [
                    {"id": "auto", "name": "HospitalReceptionist"},
                    {"id": "doctor", "name": "HospitalDoctorAgent"},
                    {"id": "admin", "name": "HospitalAdminAgent"},
                ],
            }
        )

    @app.get("/api/history")
    def api_history() -> Any:
        route_mode = request.args.get("agent", "auto")
        if route_mode not in {"auto", "admin", "doctor"}:
            return jsonify({"error": "agent must be auto, admin, or doctor"}), 400
        conversation = _conversation()
        with conversation.lock:
            return jsonify({"messages": conversation.turns})

    @app.post("/api/chat")
    def api_chat() -> Any:
        if not request.is_json:
            return jsonify({"error": "Send a JSON request body"}), 415
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object"}), 400

        route_mode = payload.get("agent", "auto")
        if not isinstance(route_mode, str) or route_mode not in {
            "auto",
            "admin",
            "doctor",
        }:
            return jsonify({"error": "agent must be auto, admin, or doctor"}), 400
        prompt = payload.get("message")
        if not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "message must not be empty"}), 400
        prompt = prompt.strip()
        if len(prompt) > MAX_PROMPT_LENGTH:
            return jsonify(
                {"error": f"message must be at most {MAX_PROMPT_LENGTH} characters"}
            ), 400

        model = os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
        database_path = _database_path()
        conversation_id = session.get("conversation_id")
        if not conversation_id:
            conversation_id = secrets.token_urlsafe(32)
            session["conversation_id"] = conversation_id
        conversation = _conversation()

        with conversation.lock:
            try:
                graph = _receptionist_graph(database_path, model)
                result = graph.invoke(
                    {
                        "route_mode": route_mode,
                        "messages_by_agent": dict(conversation.messages_by_agent),
                        "conversation_context": conversation.turns[-12:],
                        "prompt": prompt,
                        "conversation_id": conversation_id,
                    },
                    config={
                        "run_name": "HospitalReceptionist",
                        "tags": ["hospital-bots", "receptionist", route_mode],
                        "metadata": {
                            "conversation_id": conversation_id,
                            "route_mode": route_mode,
                            "model": model,
                        },
                    },
                )
                turn = result["turn"]
            except FileNotFoundError as error:
                app.logger.exception("Hospital dataset is not available")
                return jsonify({"error": str(error)}), 503
            except (
                IngestionError,
                LangChainException,
                OpenAIError,
                PineconeException,
                ValueError,
                RuntimeError,
                sqlite3.Error,
            ) as error:
                app.logger.exception("Hospital agent request failed")
                return jsonify({"error": str(error)}), 502

            user_message = {"role": "user", "content": prompt}
            assistant_message = turn.assistant_record()
            conversation.messages_by_agent = result.get(
                "messages_by_agent",
                conversation.messages_by_agent,
            )
            conversation.turns.extend((user_message, assistant_message))

        return jsonify({"messages": [user_message, assistant_message]})

    @app.post("/api/reset")
    def api_reset() -> Any:
        if not request.is_json:
            return jsonify({"error": "Send a JSON request body"}), 415
        payload = request.get_json(silent=True)
        route_mode = payload.get("agent") if isinstance(payload, dict) else None
        if not isinstance(route_mode, str) or route_mode not in {
            "auto",
            "admin",
            "doctor",
        }:
            return jsonify({"error": "agent must be auto, admin, or doctor"}), 400
        conversation = _conversation()
        with conversation.lock:
            conversation.messages_by_agent = {"admin": [], "doctor": []}
            conversation.turns.clear()
        return jsonify({"ok": True})

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the local Hospital Bots Flask web app."
    )
    parser.add_argument(
        "--host",
        default=os.getenv("HOSPITAL_BOTS_WEB_HOST", "127.0.0.1"),
        help="Bind address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=os.getenv("HOSPITAL_BOTS_WEB_PORT", "5000"),
        help="Port to serve on (default: 5000)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app = create_app()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
