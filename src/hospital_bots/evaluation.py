"""Create a synthetic LangSmith dataset and run a correctness evaluation."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from hospital_bots.chat_runtime import (
    build_admin_graph,
    build_doctor_graph,
    configure_langsmith,
    run_agent_turn,
)
from hospital_bots.ingest_vectors import IngestionError, _load_environment_file
from hospital_bots.structured_tools import HospitalDataTools

DEFAULT_DATASET_NAME = "hospital-bots-poc-eval-v1"
DEFAULT_EXPERIMENT_PREFIX = "hospital-bots-correctness"
DEFAULT_JUDGE_MODEL = "openai:gpt-4o-mini"


def _first_patient_profile(
    database_path: Path,
    data_tools: HospitalDataTools,
) -> dict[str, Any]:
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT patient_id FROM patients ORDER BY patient_id LIMIT 1"
        ).fetchone()
    if row is None:
        raise ValueError("The SQLite database contains no patient rows.")
    profile = data_tools.get_patient_profile(row[0])
    if profile is None:
        raise ValueError("Could not load the selected synthetic patient profile.")
    return profile


def evaluation_examples(
    data_tools: HospitalDataTools,
    patient_profile: dict[str, Any],
) -> list[dict[str, Any]]:
    metrics = data_tools.get_admission_metrics(
        start_date="2024-01-01",
        end_date="2024-12-31",
        group_by="department",
    )
    department_counts = [
        {
            "department": row["group_name"],
            "admissions": row["admissions"],
        }
        for row in metrics["results"]
    ]
    total_admissions = sum(row["admissions"] for row in department_counts)
    metrics_reference = json.dumps(
        {
            "year": 2024,
            "total_admissions": total_admissions,
            "admissions_by_department": department_counts,
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    full_name = " ".join(
        part
        for part in (
            patient_profile.get("first_name"),
            patient_profile.get("last_name"),
        )
        if part
    )
    profile_reference = json.dumps(
        {
            "patient_id": patient_profile["patient_id"],
            "full_name": full_name,
            "gender": patient_profile.get("gender"),
            "date_of_birth": patient_profile.get("birth_date"),
            "total_admissions_2021_2025": patient_profile.get(
                "total_admissions_2021_2025"
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    return [
        {
            "inputs": {
                "agent": "admin",
                "question": (
                    "For calendar year 2024, report the total number of admissions "
                    "and the admission count for each department. Label this as "
                    "synthetic dataset data."
                ),
            },
            "outputs": {"answer": metrics_reference},
            "metadata": {"case_id": "admin-admissions-by-department-2024"},
        },
        {
            "inputs": {
                "agent": "doctor",
                "question": (
                    f"For synthetic patient {patient_profile['patient_id']}, report "
                    "the recorded full name, gender, date of birth, and total "
                    "admissions for 2021–2025. Do not infer missing values."
                ),
            },
            "outputs": {"answer": profile_reference},
            "metadata": {"case_id": "doctor-patient-profile"},
        },
    ]


def ensure_evaluation_dataset(
    client: Any,
    dataset_name: str,
    data_tools: HospitalDataTools,
    database_path: Path,
) -> Any:
    from langsmith.utils import LangSmithNotFoundError

    try:
        return client.read_dataset(dataset_name=dataset_name)
    except LangSmithNotFoundError:
        pass

    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description=(
            "Synthetic hospital admin and doctor questions with locally computed "
            "reference answers. Versioned to keep evaluations reproducible."
        ),
        metadata={"data_source": "synthetic hospital dataset", "version": 1},
    )
    client.create_examples(
        dataset_id=dataset.id,
        examples=evaluation_examples(
            data_tools,
            _first_patient_profile(database_path, data_tools),
        ),
    )
    return dataset


def _build_target(
    admin_graph: Any,
    doctor_graph: Any,
    vector_search: Any,
    chat_model: str,
):
    doctor_lock = threading.Lock()

    def target(inputs: dict[str, Any]) -> dict[str, str]:
        agent_id = inputs.get("agent")
        question = inputs.get("question")
        if not isinstance(agent_id, str) or agent_id not in {"admin", "doctor"}:
            raise ValueError("Evaluation input agent must be admin or doctor.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Evaluation input question must not be empty.")

        if agent_id == "doctor":
            with doctor_lock:
                turn = run_agent_turn(
                    graph=doctor_graph,
                    model_messages=[],
                    prompt=question,
                    model=chat_model,
                    agent_id=agent_id,
                    conversation_id=uuid.uuid4().hex,
                    vector_search=vector_search,
                )
        else:
            turn = run_agent_turn(
                graph=admin_graph,
                model_messages=[],
                prompt=question,
                model=chat_model,
                agent_id=agent_id,
                conversation_id=uuid.uuid4().hex,
            )
        return {"answer": turn.answer}

    return target


def run_evaluation(
    database_path: Path,
    chat_model: str,
    judge_model: str,
    dataset_name: str,
    experiment_prefix: str,
    max_concurrency: int,
) -> Any:
    if not os.getenv("LANGSMITH_API_KEY"):
        raise ValueError("Set LANGSMITH_API_KEY before running an evaluation.")
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY before running an evaluation.")
    if not database_path.is_file():
        raise FileNotFoundError(
            f"SQLite database not found: {database_path}. "
            "Run `hospital-bots-load-data` first."
        )

    try:
        from langsmith import Client
        from openevals.llm import create_llm_as_judge
        from openevals.prompts import CORRECTNESS_PROMPT
    except ImportError as error:
        raise RuntimeError(
            'Install evaluation dependencies with: '
            'python -m pip install -e ".[evaluation]"'
        ) from error

    configure_langsmith()
    client = Client()
    data_tools = HospitalDataTools(database_path)
    dataset = ensure_evaluation_dataset(
        client=client,
        dataset_name=dataset_name,
        data_tools=data_tools,
        database_path=database_path,
    )

    admin_graph = build_admin_graph(str(database_path), chat_model)
    doctor_graph, vector_search = build_doctor_graph(str(database_path), chat_model)
    target = _build_target(
        admin_graph=admin_graph,
        doctor_graph=doctor_graph,
        vector_search=vector_search,
        chat_model=chat_model,
    )

    correctness_evaluator = create_llm_as_judge(
        prompt=CORRECTNESS_PROMPT,
        model=judge_model,
        feedback_key="correctness",
    )
    return client.evaluate(
        target,
        data=dataset_name,
        evaluators=[correctness_evaluator],
        experiment_prefix=experiment_prefix,
        description=(
            "Correctness evaluation of Hospital Bots agents against synthetic "
            "SQLite reference answers."
        ),
        max_concurrency=max_concurrency,
        metadata={
            "chat_model": chat_model,
            "judge_model": judge_model,
            "dataset_version": 1,
        },
        blocking=True,
    )


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Run a LangSmith correctness evaluation of the hospital agents."
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(
            os.getenv(
                "HOSPITAL_BOTS_DB_PATH",
                str(project_root / "data" / "hospital_bots.sqlite3"),
            )
        ),
        help="SQLite database created by hospital-bots-load-data",
    )
    parser.add_argument(
        "--chat-model",
        default=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        help="Agent model (default: OPENAI_CHAT_MODEL or gpt-4o-mini)",
    )
    parser.add_argument(
        "--judge-model",
        default=os.getenv("LANGSMITH_EVAL_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
        help="OpenEvals judge model (default: openai:gpt-4o-mini)",
    )
    parser.add_argument(
        "--dataset-name",
        default=os.getenv("LANGSMITH_EVAL_DATASET", DEFAULT_DATASET_NAME),
        help="LangSmith dataset name",
    )
    parser.add_argument(
        "--experiment-prefix",
        default=os.getenv("LANGSMITH_EVAL_EXPERIMENT_PREFIX", DEFAULT_EXPERIMENT_PREFIX),
        help="Prefix for the LangSmith experiment report",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        choices=range(1, 4),
        default=2,
        help="Parallel evaluation examples (1-3; default: 2)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        _load_environment_file()
    except IngestionError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 1

    args = build_parser().parse_args(argv)
    try:
        results = run_evaluation(
            database_path=args.database,
            chat_model=args.chat_model,
            judge_model=args.judge_model,
            dataset_name=args.dataset_name,
            experiment_prefix=args.experiment_prefix,
            max_concurrency=args.max_concurrency,
        )
    except (FileNotFoundError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1

    experiment_name = getattr(results, "experiment_name", None)
    experiment_url = getattr(results, "experiment_url", None)
    if experiment_url:
        print(f"LangSmith evaluation report: {experiment_url}")
    elif experiment_name:
        print(f"LangSmith evaluation report: {experiment_name}")
    else:
        print(f"LangSmith evaluation finished: {results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
