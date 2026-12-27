"""Hospital admin and doctor agent configurations."""

from __future__ import annotations

import os
from typing import Any

from hospital_bots.agent import ToolCallingAgent
from hospital_bots.agent_tools import build_admin_tools, build_doctor_tools
from hospital_bots.structured_tools import HospitalDataTools
from hospital_bots.vector_search import PineconeVectorSearch

DEFAULT_CHAT_MODEL = "gpt-4o-mini"

ADMIN_SYSTEM_PROMPT = """You are HospitalAdminAgent, a read-only assistant for hospital administrators.
Use the supplied tools for dataset questions and state the date range and filters used.
The dataset is synthetic. Physician assignments, readmission flags, and financial
amounts are derived or illustrative; label them as such. Do not invent metrics or
present estimates as real hospital billing or staffing data."""

DOCTOR_SYSTEM_PROMPT = """You are HospitalDoctorAgent, a read-only assistant over a synthetic
hospital dataset. Use exact patient/admission IDs when provided, and use structured
tools for patient and stay facts. For cohort searches, search_admissions performs
literal substring matching, not clinical ontology reasoning. For a broad heart-related
search, include relevant terms such as heart, cardiac, coronary, and myocardial, and
clearly state that keyword matching is not exhaustive. Retrieve note text only for
candidate admission IDs returned by a structured lookup. Distinguish structured records,
generated synthetic notes, and general reference knowledge. Cite note IDs and knowledge
source URLs when available. Knowledge-base answers are older general references, not
patient-specific diagnosis or treatment advice. Do not recommend or change treatment."""


class HospitalAdminAgent(ToolCallingAgent):
    def __init__(
        self,
        client: Any,
        data_tools: HospitalDataTools,
        model: str | None = None,
    ) -> None:
        super().__init__(
            client=client,
            model=model or os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL),
            system_prompt=ADMIN_SYSTEM_PROMPT,
            tools=build_admin_tools(data_tools),
        )


class HospitalDoctorAgent(ToolCallingAgent):
    def __init__(
        self,
        client: Any,
        data_tools: HospitalDataTools,
        vector_search: PineconeVectorSearch | None = None,
        model: str | None = None,
    ) -> None:
        super().__init__(
            client=client,
            model=model or os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL),
            system_prompt=DOCTOR_SYSTEM_PROMPT,
            tools=build_doctor_tools(
                data_tools,
                vector_search
                if vector_search is not None
                else PineconeVectorSearch(),
            ),
        )
