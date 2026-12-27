"""Interactive command-line chat for the hospital agents."""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from hospital_bots.agent import ToolCallingAgent
from hospital_bots.agents import HospitalAdminAgent, HospitalDoctorAgent
from hospital_bots.ingest_vectors import IngestionError, _load_environment_file
from hospital_bots.structured_tools import HospitalDataTools


class ChatAgent(Protocol):
    def ask(self, question: str) -> str: ...

    def reset(self) -> None: ...


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chat with the hospital administration or doctor agent."
    )
    parser.add_argument(
        "--agent",
        choices=("admin", "doctor"),
        default="doctor",
        help="Agent to chat with (default: doctor)",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(
            os.getenv(
                "HOSPITAL_BOTS_DB_PATH",
                str(_project_root() / "data" / "hospital_bots.sqlite3"),
            )
        ),
        help="SQLite database created by hospital-bots-load-data",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        help="OpenAI chat model (or set OPENAI_CHAT_MODEL)",
    )
    return parser


def run_chat(
    agent: ChatAgent,
    agent_name: str,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    output_fn(
        f"Chatting with {agent_name}. Enter /reset to clear chat history "
        "or /exit to quit."
    )
    while True:
        try:
            question = input_fn("You> ").strip()
        except EOFError:
            output_fn("")
            return
        except KeyboardInterrupt:
            output_fn("\nGoodbye.")
            return

        if question.lower() in {"/exit", "/quit"}:
            output_fn("Goodbye.")
            return
        if question.lower() == "/reset":
            agent.reset()
            output_fn("Chat history cleared.")
            continue
        if not question:
            continue

        answer = agent.ask(question)
        output_fn(f"{agent_name}> {answer}")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if "--help" not in arguments:
        try:
            _load_environment_file()
        except IngestionError as error:
            print(f"Configuration error: {error}", file=sys.stderr)
            return 1

    args = build_parser().parse_args(arguments)
    if not args.database.is_file():
        print(
            f"SQLite database not found: {args.database}. "
            "Run `hospital-bots-load-data` first.",
            file=sys.stderr,
        )
        return 1

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(
            "OPENAI_API_KEY is missing. Add it to the project environment.",
            file=sys.stderr,
        )
        return 1
    try:
        from openai import OpenAI, OpenAIError
        from pinecone.exceptions import PineconeException
    except ImportError:
        print(
            'Install the agent dependencies with: python -m pip install -e ".[ingestion]"',
            file=sys.stderr,
        )
        return 1

    try:
        client = OpenAI(api_key=api_key)
        data_tools = HospitalDataTools(args.database)
        if args.agent == "admin":
            agent: ToolCallingAgent = HospitalAdminAgent(
                client,
                data_tools,
                model=args.model,
            )
            agent_name = "HospitalAdminAgent"
        else:
            agent = HospitalDoctorAgent(
                client,
                data_tools,
                model=args.model,
            )
            agent_name = "HospitalDoctorAgent"
        run_chat(agent, agent_name)
    except OpenAIError as error:
        print(f"OpenAI request failed: {error}", file=sys.stderr)
        return 1
    except PineconeException as error:
        print(f"Pinecone request failed: {error}", file=sys.stderr)
        return 1
    except (
        IngestionError,
        RuntimeError,
        ValueError,
        FileNotFoundError,
        sqlite3.Error,
    ) as error:
        print(f"Agent startup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
