"""Read-only structured data tools shared by the hospital agents."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Sequence


class HospitalDataTools:
    """Query the imported SQLite dataset using narrow, read-only operations."""

    def __init__(self, database_path: Path | str) -> None:
        self.database_path = str(database_path)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self.database_path != ":memory:" and not Path(self.database_path).is_file():
            raise FileNotFoundError(
                f"Hospital database not found: {self.database_path}. "
                "Run `hospital-bots-load-data` first."
            )
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        try:
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _validate_limit(limit: int, maximum: int = 200) -> None:
        if not 1 <= limit <= maximum:
            raise ValueError(f"limit must be between 1 and {maximum}")

    @staticmethod
    def _date_filters(
        start_date: str | None,
        end_date: str | None,
        column: str = "a.admit_datetime",
    ) -> tuple[list[str], list[str]]:
        clauses: list[str] = []
        parameters: list[str] = []
        for label, value, operator in (
            ("start_date", start_date, ">="),
            ("end_date", end_date, "<="),
        ):
            if value is None:
                continue
            try:
                date.fromisoformat(value)
            except ValueError as error:
                raise ValueError(f"{label} must use YYYY-MM-DD format") from error
            clauses.append(f"date({column}) {operator} date(?)")
            parameters.append(value)
        if start_date and end_date and start_date > end_date:
            raise ValueError("start_date must not be later than end_date")
        return clauses, parameters

    @staticmethod
    def _dict_rows(rows: Sequence[sqlite3.Row]) -> list[dict[str, Any]]:
        return [dict(row) for row in rows]

    def get_admission_metrics(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        department: str | None = None,
        group_by: str = "department",
    ) -> dict[str, Any]:
        groups = {
            "department": "a.department",
            "admission_type": "a.admission_type",
            "none": None,
        }
        if group_by not in groups:
            raise ValueError("group_by must be department, admission_type, or none")

        clauses, parameters = self._date_filters(start_date, end_date)
        if department:
            clauses.append("a.department = ?")
            parameters.append(department)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        group_column = groups[group_by]
        select_group = f"{group_column} AS group_name, " if group_column else ""
        group_clause = f"GROUP BY {group_column}" if group_column else ""
        order_clause = f"ORDER BY {group_column}" if group_column else ""
        query = f"""
            SELECT {select_group}
                COUNT(*) AS admissions,
                ROUND(AVG(CAST(a.length_of_stay_days AS REAL)), 2)
                    AS average_length_of_stay_days,
                SUM(CASE WHEN a.icu_stay = 'Yes' THEN 1 ELSE 0 END)
                    AS icu_admissions,
                SUM(CASE WHEN a.readmitted_within_30_days = 'Yes' THEN 1 ELSE 0 END)
                    AS readmitted_admissions,
                ROUND(SUM(CAST(a.bill_amount AS REAL)), 2)
                    AS estimated_bill_total
            FROM admissions AS a
            {where}
            {group_clause}
            {order_clause}
        """
        with self._connection() as connection:
            rows = self._dict_rows(connection.execute(query, parameters).fetchall())
        return {
            "group_by": group_by,
            "results": rows,
            "provenance": {
                "icu_and_readmission_fields": "derived",
                "estimated_bill_total": "illustrative/derived",
            },
        }

    def get_physician_workload(
        self,
        department: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        self._validate_limit(limit)
        clauses, parameters = self._date_filters(start_date, end_date)
        if department:
            clauses.append("p.department = ?")
            parameters.append(department)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        parameters.append(limit)
        query = f"""
            SELECT p.physician_id, p.name, p.department,
                COUNT(a.admission_id) AS assigned_admissions
            FROM physicians AS p
            LEFT JOIN admissions AS a ON a.physician_id = p.physician_id
            {where}
            GROUP BY p.physician_id, p.name, p.department
            ORDER BY assigned_admissions DESC, p.name
            LIMIT ?
        """
        with self._connection() as connection:
            rows = self._dict_rows(connection.execute(query, parameters).fetchall())
        return {
            "physicians": rows,
            "count_semantics": "assigned admissions; physician assignment is derived",
        }

    def get_stay_financial_summary(self, admission_id: str) -> dict[str, Any] | None:
        query = """
            SELECT admission_id, clinical_charges, room_charges, bill_amount,
                insurance_paid, patient_paid
            FROM admissions
            WHERE admission_id = ?
        """
        with self._connection() as connection:
            row = connection.execute(query, (admission_id,)).fetchone()
        if row is None:
            return None
        return {
            "admission_id": admission_id,
            "amounts_usd": dict(row),
            "is_illustrative": True,
            "note": "Room charges and payer amounts are derived/illustrative estimates.",
        }

    def get_patient_profile(self, patient_id: str) -> dict[str, Any] | None:
        query = """
            SELECT patient_id, first_name, last_name, gender, birth_date,
                age_at_2025_12_31_or_death, city, state,
                total_admissions_2021_2025
            FROM patients
            WHERE patient_id = ?
        """
        with self._connection() as connection:
            row = connection.execute(query, (patient_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_patient_admissions(
        self,
        patient_id: str,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        self._validate_limit(limit)
        clauses = ["a.patient_id = ?"]
        parameters: list[str | int] = [patient_id]
        date_clauses, date_parameters = self._date_filters(start_date, end_date)
        clauses.extend(date_clauses)
        parameters.extend(date_parameters)
        parameters.append(limit)
        query = f"""
            SELECT a.admission_id, a.patient_id, a.admission_type,
                a.admit_datetime, a.discharge_datetime, a.length_of_stay_hours,
                a.length_of_stay_days, a.reason_for_admission, a.department,
                a.discharge_status
            FROM admissions AS a
            WHERE {' AND '.join(clauses)}
            ORDER BY a.admit_datetime DESC
            LIMIT ?
        """
        with self._connection() as connection:
            return self._dict_rows(
                connection.execute(query, parameters).fetchall()
            )

    def get_admission_summary(self, admission_id: str) -> dict[str, Any] | None:
        admission_query = """
            SELECT admission_id, patient_id, admission_type, admission_source,
                admit_datetime, discharge_datetime, length_of_stay_hours,
                length_of_stay_days, los_basis, reason_for_admission,
                reason_snomed_code, department, icu_stay, icu_days,
                physician_id, attending_physician, discharge_status
            FROM admissions
            WHERE admission_id = ?
        """
        diagnoses_query = """
            SELECT diagnosis_date, snomed_code, diagnosis, resolved_date
            FROM admission_diagnoses
            WHERE admission_id = ?
            ORDER BY diagnosis_date
        """
        procedures_query = """
            SELECT procedure_datetime, snomed_code, procedure, reason, cost
            FROM admission_procedures
            WHERE admission_id = ?
            ORDER BY procedure_datetime
        """
        with self._connection() as connection:
            admission = connection.execute(
                admission_query, (admission_id,)
            ).fetchone()
            if admission is None:
                return None
            diagnoses = self._dict_rows(
                connection.execute(diagnoses_query, (admission_id,)).fetchall()
            )
            procedures = self._dict_rows(
                connection.execute(procedures_query, (admission_id,)).fetchall()
            )
        return {
            "admission": dict(admission),
            "diagnoses": diagnoses,
            "procedures": procedures,
        }

    def get_patient_conditions(
        self,
        patient_id: str,
        active_only: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        self._validate_limit(limit)
        clauses = ["patient_id = ?"]
        parameters: list[str | int] = [patient_id]
        if active_only:
            clauses.append("status = 'Active'")
        parameters.append(limit)
        query = f"""
            SELECT condition, snomed_code, onset_date, resolved_date, status
            FROM patient_conditions
            WHERE {' AND '.join(clauses)}
            ORDER BY onset_date DESC
            LIMIT ?
        """
        with self._connection() as connection:
            return self._dict_rows(
                connection.execute(query, parameters).fetchall()
            )

    def get_medication_history(
        self,
        patient_id: str,
        admission_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        self._validate_limit(limit)
        clauses = ["patient_id = ?"]
        parameters: list[str | int] = [patient_id]
        if admission_id:
            clauses.append("(admission_id = ? OR admission_id = '')")
            parameters.append(admission_id)
        if status:
            clauses.append("status = ?")
            parameters.append(status)
        parameters.append(limit)
        query = f"""
            SELECT patient_id, admission_id, start_date, stop_date, rxnorm_code,
                medication, generic_name, reason, dispenses, total_cost, status
            FROM medications
            WHERE {' AND '.join(clauses)}
            ORDER BY start_date DESC
            LIMIT ?
        """
        with self._connection() as connection:
            medications = self._dict_rows(
                connection.execute(query, parameters).fetchall()
            )
        for medication in medications:
            linked_admission = medication.get("admission_id") or None
            medication["admission_id"] = linked_admission
            medication["linked_to_requested_admission"] = (
                linked_admission == admission_id if admission_id else None
            )
        return {
            "medications": medications,
            "unlinked_record_note": (
                "Rows without admission_id cannot be attributed to the requested stay."
            ),
        }

    def get_patient_allergies(self, patient_id: str) -> list[dict[str, Any]]:
        query = """
            SELECT allergen, type, category, reaction, severity, recorded_date
            FROM allergies
            WHERE patient_id = ?
            ORDER BY recorded_date DESC
        """
        with self._connection() as connection:
            return self._dict_rows(connection.execute(query, (patient_id,)).fetchall())

    def get_admission_reason_coverage(
        self,
        reason_for_admission: str,
    ) -> dict[str, Any] | None:
        query = """
            SELECT reason_for_admission, admissions, kb_topic, kb_source,
                kb_qa_pairs, match_score, covered
            FROM kb_coverage_for_admission_reasons
            WHERE reason_for_admission = ?
        """
        with self._connection() as connection:
            row = connection.execute(query, (reason_for_admission,)).fetchone()
        if row is None:
            return None
        return {
            **dict(row),
            "coverage_semantics": (
                "Rule-based topic match; coverage does not guarantee relevance."
            ),
        }

    def get_admission_notes(
        self,
        admission_id: str,
        note_type: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        self._validate_limit(limit, maximum=20)
        clauses = ["admission_id = ?"]
        parameters: list[str | int] = [admission_id]
        if note_type:
            clauses.append("note_type = ?")
            parameters.append(note_type)
        parameters.append(limit)
        query = f"""
            SELECT note_id, admission_id, patient_id, note_type, note_datetime,
                author_physician_id, author, note_text
            FROM clinical_notes
            WHERE {' AND '.join(clauses)}
            ORDER BY note_datetime DESC
            LIMIT ?
        """
        with self._connection() as connection:
            return self._dict_rows(
                connection.execute(query, parameters).fetchall()
            )

    def search_admissions(
        self,
        diagnosis_terms: Sequence[str],
        min_stay_days: float = 7,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        self._validate_limit(limit, maximum=100)
        terms = [term.strip() for term in diagnosis_terms if term.strip()]
        if not terms:
            raise ValueError("Provide one or more diagnosis_terms")
        if min_stay_days < 0:
            raise ValueError("min_stay_days cannot be negative")

        diagnosis_matches = " OR ".join(
            "instr(lower(COALESCE({alias}.diagnosis, '')), lower(?)) > 0"
            for _ in terms
        )
        reason_matches = " OR ".join(
            "instr(lower(COALESCE(a.reason_for_admission, '')), lower(?)) > 0"
            for _ in terms
        )
        selected_diagnoses = diagnosis_matches.format(alias="d")
        subquery_diagnoses = diagnosis_matches.format(alias="dx")
        where_reason_matches = reason_matches
        where_diagnoses = subquery_diagnoses
        query = f"""
            SELECT a.admission_id, a.patient_id, p.first_name, p.last_name,
                a.admit_datetime, a.discharge_datetime, a.length_of_stay_hours,
                a.length_of_stay_days, a.reason_for_admission, a.department,
                GROUP_CONCAT(DISTINCT CASE WHEN ({selected_diagnoses})
                    THEN d.diagnosis END) AS matching_diagnoses,
                GROUP_CONCAT(DISTINCT CASE WHEN ({selected_diagnoses})
                    THEN d.snomed_code END) AS matching_snomed_codes
            FROM admissions AS a
            JOIN patients AS p ON p.patient_id = a.patient_id
            LEFT JOIN admission_diagnoses AS d ON d.admission_id = a.admission_id
            WHERE CAST(a.length_of_stay_hours AS REAL) > ?
                AND (
                    ({where_reason_matches})
                    OR EXISTS (
                        SELECT 1 FROM admission_diagnoses AS dx
                        WHERE dx.admission_id = a.admission_id
                            AND ({where_diagnoses})
                    )
                )
            GROUP BY a.admission_id
            ORDER BY CAST(a.length_of_stay_hours AS REAL) DESC
            LIMIT ?
        """
        parameters: list[str | int | float] = [
            *terms,
            *terms,
            min_stay_days * 24,
            *terms,
            *terms,
            limit,
        ]
        with self._connection() as connection:
            rows = self._dict_rows(connection.execute(query, parameters).fetchall())
        return rows
