import unittest
from pathlib import Path

from hospital_bots.agent_tools import (
    AgentTool,
    ToolInvocationError,
    ToolRegistry,
    build_admin_tools,
    build_doctor_tools,
)
from hospital_bots.structured_tools import HospitalDataTools
from hospital_bots.vector_search import PineconeVectorSearch


class AgentToolTests(unittest.TestCase):
    def test_tool_registry_dispatches_json_arguments(self) -> None:
        registry = ToolRegistry(
            [
                AgentTool(
                    name="echo",
                    description="Echo one string",
                    parameters={
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "required": ["value"],
                    },
                    handler=lambda value: {"value": value},
                )
            ]
        )

        self.assertEqual(registry.call("echo", '{"value":"ok"}'), {"value": "ok"})
        with self.assertRaises(ToolInvocationError):
            registry.call("echo", "not json")

    def test_agent_tool_sets_are_separated(self) -> None:
        data_tools = HospitalDataTools(Path("unused.sqlite3"))
        vector_search = PineconeVectorSearch(
            openai_client=object(),
            index=object(),
            dimensions=3,
        )

        admin_names = {
            item["function"]["name"]
            for item in build_admin_tools(data_tools).definitions
        }
        doctor_names = {
            item["function"]["name"]
            for item in build_doctor_tools(data_tools, vector_search).definitions
        }

        self.assertIn("get_admission_metrics", admin_names)
        self.assertNotIn("get_patient_profile", admin_names)
        self.assertIn("get_patient_profile", doctor_names)
        self.assertIn("search_clinical_notes", doctor_names)
        self.assertIn("search_medical_knowledge", doctor_names)


if __name__ == "__main__":
    unittest.main()
