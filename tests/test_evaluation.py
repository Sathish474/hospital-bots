from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from langsmith.utils import LangSmithNotFoundError

from hospital_bots.chat_runtime import configure_langsmith
from hospital_bots.evaluation import (
    _build_target,
    ensure_evaluation_dataset,
    evaluation_examples,
)


class FakeDataTools:
    def get_admission_metrics(self, **kwargs):
        self.metrics_kwargs = kwargs
        return {
            "results": [
                {"group_name": "Cardiology", "admissions": 3},
                {"group_name": "Emergency", "admissions": 7},
            ]
        }


class FakeDataset:
    id = "dataset-id"


class ExistingDatasetClient:
    def __init__(self):
        self.created = False

    def read_dataset(self, *, dataset_name):
        self.dataset_name = dataset_name
        return FakeDataset()

    def create_dataset(self, **kwargs):
        self.created = True
        raise AssertionError("Existing dataset should not be recreated.")

    def create_examples(self, **kwargs):
        raise AssertionError("Existing dataset should not be seeded again.")


class MissingDatasetClient:
    def __init__(self):
        self.examples = None

    def read_dataset(self, *, dataset_name):
        raise LangSmithNotFoundError("dataset missing")

    def create_dataset(self, **kwargs):
        return FakeDataset()

    def create_examples(self, *, dataset_id, examples):
        self.examples = examples


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "patient_id": "P00001",
            "first_name": "Avery",
            "last_name": "Patient",
            "gender": "Female",
            "birth_date": "1980-02-03",
            "total_admissions_2021_2025": 2,
        }

    def test_examples_include_database_reference_answers(self):
        data_tools = FakeDataTools()

        examples = evaluation_examples(data_tools, self.profile)

        self.assertEqual(data_tools.metrics_kwargs["start_date"], "2024-01-01")
        self.assertEqual(data_tools.metrics_kwargs["end_date"], "2024-12-31")
        metrics_answer = json.loads(examples[0]["outputs"]["answer"])
        self.assertEqual(metrics_answer["total_admissions"], 10)
        self.assertEqual(
            metrics_answer["admissions_by_department"],
            [
                {"department": "Cardiology", "admissions": 3},
                {"department": "Emergency", "admissions": 7},
            ],
        )
        profile_answer = json.loads(examples[1]["outputs"]["answer"])
        self.assertEqual(profile_answer["full_name"], "Avery Patient")
        self.assertEqual(profile_answer["date_of_birth"], "1980-02-03")

    def test_target_dispatches_to_requested_agent_and_scopes_vector_search(self):
        class Turn:
            answer = "Synthetic answer"

        with patch(
            "hospital_bots.evaluation.run_agent_turn",
            return_value=Turn(),
        ) as run_turn:
            target = _build_target(
                admin_graph="admin-graph",
                doctor_graph="doctor-graph",
                vector_search="vector-search",
                chat_model="test-model",
            )
            admin_result = target({"agent": "admin", "question": "Admin question"})
            doctor_result = target({"agent": "doctor", "question": "Doctor question"})

        self.assertEqual(admin_result, {"answer": "Synthetic answer"})
        self.assertEqual(doctor_result, {"answer": "Synthetic answer"})
        self.assertEqual(run_turn.call_args_list[0].kwargs["graph"], "admin-graph")
        self.assertNotIn("vector_search", run_turn.call_args_list[0].kwargs)
        self.assertEqual(run_turn.call_args_list[1].kwargs["graph"], "doctor-graph")
        self.assertEqual(
            run_turn.call_args_list[1].kwargs["vector_search"],
            "vector-search",
        )

    def test_target_rejects_unknown_agents(self):
        target = _build_target("admin", "doctor", "vectors", "test-model")
        with self.assertRaisesRegex(ValueError, "agent must be admin or doctor"):
            target({"agent": [], "question": "Question"})

    def test_existing_dataset_is_not_reseeded(self):
        client = ExistingDatasetClient()

        dataset = ensure_evaluation_dataset(
            client,
            "stable-eval-dataset",
            FakeDataTools(),
            database_path=Path("unused.sqlite3"),
        )

        self.assertEqual(dataset.id, "dataset-id")
        self.assertFalse(client.created)

    def test_missing_dataset_is_created_and_seeded(self):
        client = MissingDatasetClient()
        data_tools = FakeDataTools()

        with patch(
            "hospital_bots.evaluation._first_patient_profile",
            return_value=self.profile,
        ):
            dataset = ensure_evaluation_dataset(
                client,
                "stable-eval-dataset",
                data_tools,
                database_path=Path("unused.sqlite3"),
            )

        self.assertEqual(dataset.id, "dataset-id")
        self.assertEqual(len(client.examples), 2)
        self.assertEqual(client.examples[1]["inputs"]["agent"], "doctor")

    def test_langsmith_endpoint_default_and_explicit_override(self):
        with patch.dict(os.environ, {"LANGSMITH_API_KEY": "test-key"}, clear=True):
            self.assertTrue(configure_langsmith())
            self.assertEqual(
                os.environ["LANGSMITH_ENDPOINT"],
                "https://aws.api.smith.langchain.com",
            )

        with patch.dict(
            os.environ,
            {
                "LANGSMITH_API_KEY": "test-key",
                "LANGSMITH_ENDPOINT": "https://custom.example",
            },
            clear=True,
        ):
            configure_langsmith()
            self.assertEqual(
                os.environ["LANGSMITH_ENDPOINT"],
                "https://custom.example",
            )


if __name__ == "__main__":
    unittest.main()
