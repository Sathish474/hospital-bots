"""Function-tool definitions and registries for the hospital agents."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from hospital_bots.structured_tools import HospitalDataTools
from hospital_bots.vector_search import PineconeVectorSearch


class ToolInvocationError(Exception):
    """A tool name or argument payload could not be dispatched."""


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def as_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self, tools: list[AgentTool]) -> None:
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("Tool names must be unique")

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [tool.as_openai_tool() for tool in self._tools.values()]

    def call(
        self,
        name: str,
        arguments: str | Mapping[str, Any],
    ) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolInvocationError(f"Unknown tool: {name}")
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError as error:
                raise ToolInvocationError("Tool arguments are not valid JSON") from error
        else:
            parsed = dict(arguments)
        if not isinstance(parsed, dict):
            raise ToolInvocationError("Tool arguments must be a JSON object")
        return tool.handler(**parsed)


def _object_schema(
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def build_admin_tools(data: HospitalDataTools) -> ToolRegistry:
    return ToolRegistry(
        [
            AgentTool(
                name="get_admission_metrics",
                description=(
                    "Return aggregate stay counts, length of stay, ICU counts, "
                    "readmission flags, and estimated bill totals for a date range."
                ),
                parameters=_object_schema(
                    {
                        "start_date": {"type": "string", "description": "Inclusive YYYY-MM-DD"},
                        "end_date": {"type": "string", "description": "Inclusive YYYY-MM-DD"},
                        "department": {"type": "string"},
                        "group_by": {
                            "type": "string",
                            "enum": ["department", "admission_type", "none"],
                        },
                    },
                    [],
                ),
                handler=data.get_admission_metrics,
            ),
            AgentTool(
                name="get_physician_workload",
                description=(
                    "Summarize admissions assigned to physicians; assignments are derived "
                    "and are not verified clinician workload."
                ),
                parameters=_object_schema(
                    {
                        "department": {"type": "string"},
                        "start_date": {"type": "string", "description": "Inclusive YYYY-MM-DD"},
                        "end_date": {"type": "string", "description": "Inclusive YYYY-MM-DD"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                    },
                    [],
                ),
                handler=data.get_physician_workload,
            ),
            AgentTool(
                name="get_stay_financial_summary",
                description=(
                    "Return illustrative financial fields for one admission. "
                    "These are not actual billing or reimbursement values."
                ),
                parameters=_object_schema(
                    {"admission_id": {"type": "string"}},
                    ["admission_id"],
                ),
                handler=data.get_stay_financial_summary,
            ),
        ]
    )


def build_doctor_tools(
    data: HospitalDataTools,
    vector_search: PineconeVectorSearch,
) -> ToolRegistry:
    return ToolRegistry(
        [
            AgentTool(
                name="get_patient_profile",
                description="Look up the synthetic patient profile by exact patient_id.",
                parameters=_object_schema(
                    {"patient_id": {"type": "string"}},
                    ["patient_id"],
                ),
                handler=data.get_patient_profile,
            ),
            AgentTool(
                name="list_patient_admissions",
                description="List a patient's hospital stays, optionally filtered by dates.",
                parameters=_object_schema(
                    {
                        "patient_id": {"type": "string"},
                        "start_date": {"type": "string", "description": "Inclusive YYYY-MM-DD"},
                        "end_date": {"type": "string", "description": "Inclusive YYYY-MM-DD"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                    },
                    ["patient_id"],
                ),
                handler=data.list_patient_admissions,
            ),
            AgentTool(
                name="get_admission_summary",
                description=(
                    "Get one stay's structured details, associated diagnoses, and procedures."
                ),
                parameters=_object_schema(
                    {"admission_id": {"type": "string"}},
                    ["admission_id"],
                ),
                handler=data.get_admission_summary,
            ),
            AgentTool(
                name="get_patient_conditions",
                description="List a patient's recorded conditions and status.",
                parameters=_object_schema(
                    {
                        "patient_id": {"type": "string"},
                        "active_only": {"type": "boolean"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                    },
                    ["patient_id"],
                ),
                handler=data.get_patient_conditions,
            ),
            AgentTool(
                name="get_medication_history",
                description=(
                    "List recorded medications. Stay-linked and unlinked rows are "
                    "distinguished; an unlinked medication cannot be attributed to a stay."
                ),
                parameters=_object_schema(
                    {
                        "patient_id": {"type": "string"},
                        "admission_id": {"type": "string"},
                        "status": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                    },
                    ["patient_id"],
                ),
                handler=data.get_medication_history,
            ),
            AgentTool(
                name="get_patient_allergies",
                description=(
                    "Return recorded allergies and any available reaction/severity details."
                ),
                parameters=_object_schema(
                    {"patient_id": {"type": "string"}},
                    ["patient_id"],
                ),
                handler=data.get_patient_allergies,
            ),
            AgentTool(
                name="check_admission_reason_coverage",
                description=(
                    "Look up the dataset's rule-based knowledge-base coverage for an exact "
                    "admission reason. A positive match does not guarantee relevance."
                ),
                parameters=_object_schema(
                    {"reason_for_admission": {"type": "string"}},
                    ["reason_for_admission"],
                ),
                handler=data.get_admission_reason_coverage,
            ),
            AgentTool(
                name="get_admission_notes",
                description=(
                    "Fetch a limited number of synthetic notes for an exact admission_id."
                ),
                parameters=_object_schema(
                    {
                        "admission_id": {"type": "string"},
                        "note_type": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                    },
                    ["admission_id"],
                ),
                handler=data.get_admission_notes,
            ),
            AgentTool(
                name="search_admissions",
                description=(
                    "Find stays whose reason or structured diagnosis contains one of the "
                    "provided literal terms, with length of stay strictly greater than "
                    "min_stay_days. This is keyword matching, not an ontology or clinical "
                    "interpretation."
                ),
                parameters=_object_schema(
                    {
                        "diagnosis_terms": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "min_stay_days": {"type": "number", "minimum": 0},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                    ["diagnosis_terms"],
                ),
                handler=data.search_admissions,
            ),
            AgentTool(
                name="search_clinical_notes",
                description=(
                    "Semantically retrieve note passages only from the supplied candidate "
                    "admission IDs. Use search_admissions or a patient stay lookup first."
                ),
                parameters=_object_schema(
                    {
                        "query": {"type": "string"},
                        "admission_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                    },
                    ["query", "admission_ids"],
                ),
                handler=vector_search.search_clinical_notes,
            ),
            AgentTool(
                name="search_medical_knowledge",
                description=(
                    "Search general MedQuAD reference Q&A and return answers with source "
                    "URLs. This is not patient-specific treatment advice."
                ),
                parameters=_object_schema(
                    {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                        "topic": {"type": "string"},
                        "question_type": {"type": "string"},
                    },
                    ["query"],
                ),
                handler=vector_search.search_medical_knowledge,
            ),
        ]
    )
