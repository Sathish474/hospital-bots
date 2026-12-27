import csv
import tempfile
import unittest
from pathlib import Path

from hospital_bots.data_store import load_dataset
from hospital_bots.structured_tools import HospitalDataTools


class StructuredToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self.temporary_directory.name) / "dataset"
        self.dataset_dir.mkdir()
        self.database_path = Path(self.temporary_directory.name) / "hospital.sqlite3"
        self._write(
            "patients.csv",
            ["patient_id", "first_name", "last_name", "gender", "birth_date",
             "age_at_2025_12_31_or_death", "city", "state",
             "total_admissions_2021_2025"],
            [
                ["P1", "Alex", "Example", "F", "1980-01-01", "45", "Boston", "MA", "2"],
                ["P2", "Sam", "Example", "M", "1970-01-01", "55", "Salem", "MA", "1"],
            ],
        )
        self._write(
            "physicians.csv",
            ["physician_id", "name", "gender", "department", "hospital",
             "admissions_handled"],
            [["DR1", "Dr Example", "F", "Cardiology", "Synthetic Hospital", "2"]],
        )
        admission_columns = [
            "admission_id", "patient_id", "admission_type", "admission_source",
            "admit_datetime", "discharge_datetime", "length_of_stay_hours",
            "length_of_stay_days", "los_basis", "reason_for_admission",
            "reason_snomed_code", "department", "icu_stay", "icu_days",
            "physician_id", "attending_physician", "discharge_status",
            "readmitted_within_30_days", "clinical_charges", "room_charges",
            "bill_amount", "insurance_paid", "patient_paid",
        ]
        self._write(
            "admissions.csv",
            admission_columns,
            [
                [
                    "ADM1", "P1", "Inpatient", "Emergency department",
                    "2025-01-01 00:00", "2025-01-08 01:00", "169", "8",
                    "Synthea encounter times", "Heart failure", "C1",
                    "Cardiology", "Yes", "2", "DR1", "Dr Example",
                    "Discharged home", "No", "100", "200", "300", "200", "100",
                ],
                [
                    "ADM2", "P2", "Inpatient", "Emergency department",
                    "2025-01-02 00:00", "2025-01-09 00:00", "168", "7",
                    "Synthea encounter times", "Heart failure", "C1",
                    "Cardiology", "No", "0", "DR1", "Dr Example",
                    "Discharged home", "Yes", "100", "200", "300", "200", "100",
                ],
                [
                    "ADM3", "P2", "Inpatient", "Elective / planned",
                    "2025-02-01 00:00", "2025-02-10 00:00", "216", "9",
                    "Synthea encounter times", "Migraine", "C2",
                    "Neurology", "No", "0", "DR1", "Dr Example",
                    "Discharged home", "No", "100", "200", "300", "200", "100",
                ],
            ],
        )
        self._write(
            "admission_diagnoses.csv",
            ["admission_id", "patient_id", "diagnosis_date", "snomed_code",
             "diagnosis", "resolved_date"],
            [
                ["ADM1", "P1", "2025-01-01", "C1", "Heart failure", ""],
                ["ADM2", "P2", "2025-01-02", "C1", "Heart failure", ""],
                ["ADM3", "P2", "2025-02-01", "C2", "Migraine", ""],
            ],
        )
        self._write(
            "admission_procedures.csv",
            ["admission_id", "patient_id", "procedure_datetime", "snomed_code",
             "procedure", "reason", "cost"],
            [["ADM1", "P1", "2025-01-02", "P1", "Procedure one", "Reason", "25"]],
        )
        self._write(
            "patient_conditions.csv",
            ["patient_id", "condition", "snomed_code", "onset_date",
             "resolved_date", "status"],
            [["P1", "Heart failure", "C1", "2025-01-01", "", "Active"]],
        )
        self._write(
            "medications.csv",
            ["patient_id", "admission_id", "start_date", "stop_date",
             "rxnorm_code", "medication", "generic_name", "reason",
             "dispenses", "total_cost", "status"],
            [
                ["P1", "ADM1", "2025-01-01", "", "R1", "Medicine A",
                 "Drug A", "Reason", "1", "10", "Active"],
                ["P1", "", "2024-01-01", "2024-02-01", "R2", "Medicine B",
                 "Drug B", "Reason", "1", "20", "Stopped"],
            ],
        )
        self._write(
            "allergies.csv",
            ["patient_id", "allergen", "type", "category", "reaction",
             "severity", "recorded_date"],
            [["P1", "Allergen", "Allergy", "food", "", "", "2024-01-01"]],
        )
        self._write(
            "clinical_notes.csv",
            ["note_id", "admission_id", "patient_id", "note_type",
             "note_datetime", "author_physician_id", "author", "note_text",
             "note_words"],
            [["N1", "ADM1", "P1", "Progress Note", "2025-01-02",
              "DR1", "Dr Example", "Synthetic note text", "3"]],
        )
        self._write(
            "kb_coverage_for_admission_reasons.csv",
            ["reason_for_admission", "admissions", "kb_topic", "kb_source",
             "kb_qa_pairs", "match_score", "covered"],
            [["Heart failure", "5", "Heart failure", "MedlinePlus", "10",
              "0.8", "Yes"]],
        )
        load_dataset(
            self.database_path,
            self.dataset_dir,
            files=(
                "patients",
                "physicians",
                "admissions",
                "admission_diagnoses",
                "admission_procedures",
                "patient_conditions",
                "medications",
                "allergies",
                "clinical_notes",
                "kb_coverage_for_admission_reasons",
            ),
        )
        self.tools = HospitalDataTools(self.database_path)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write(
        self,
        filename: str,
        columns: list[str],
        rows: list[list[str]],
    ) -> None:
        with (self.dataset_dir / filename).open(
            "w",
            newline="",
            encoding="utf-8",
        ) as output:
            writer = csv.writer(output)
            writer.writerow(columns)
            writer.writerows(rows)

    def test_loads_source_rows_and_returns_admission_metrics(self) -> None:
        metrics = self.tools.get_admission_metrics(
            start_date="2025-01-01",
            end_date="2025-01-31",
            group_by="none",
        )

        self.assertEqual(metrics["results"][0]["admissions"], 2)
        self.assertEqual(metrics["results"][0]["icu_admissions"], 1)
        self.assertEqual(metrics["results"][0]["readmitted_admissions"], 1)
        self.assertEqual(
            metrics["provenance"]["estimated_bill_total"],
            "illustrative/derived",
        )

    def test_search_admissions_uses_strict_hours_threshold(self) -> None:
        matches = self.tools.search_admissions(
            diagnosis_terms=["heart"],
            min_stay_days=7,
        )

        self.assertEqual([row["admission_id"] for row in matches], ["ADM1"])
        self.assertEqual(matches[0]["matching_diagnoses"], "Heart failure")
        self.assertEqual(matches[0]["patient_id"], "P1")

    def test_patient_context_tools_keep_unlinked_medication_explicit(self) -> None:
        profile = self.tools.get_patient_profile("P1")
        medications = self.tools.get_medication_history("P1", admission_id="ADM1")
        notes = self.tools.get_admission_notes("ADM1")

        self.assertEqual(profile["first_name"], "Alex")
        self.assertEqual(len(medications["medications"]), 2)
        self.assertEqual(
            [item["linked_to_requested_admission"] for item in medications["medications"]],
            [True, False],
        )
        self.assertEqual(notes[0]["note_id"], "N1")

    def test_admission_summary_contains_diagnoses_and_procedures(self) -> None:
        summary = self.tools.get_admission_summary("ADM1")

        self.assertEqual(summary["admission"]["patient_id"], "P1")
        self.assertEqual(summary["diagnoses"][0]["diagnosis"], "Heart failure")
        self.assertEqual(summary["procedures"][0]["procedure"], "Procedure one")

    def test_knowledge_coverage_is_exact_and_explains_heuristic(self) -> None:
        coverage = self.tools.get_admission_reason_coverage("Heart failure")
        missing = self.tools.get_admission_reason_coverage("Unknown reason")

        self.assertEqual(coverage["covered"], "Yes")
        self.assertIn("does not guarantee", coverage["coverage_semantics"])
        self.assertIsNone(missing)


if __name__ == "__main__":
    unittest.main()
