import importlib.util
import json
import unittest
from unittest.mock import patch

from hospital_bots.agent_tools import AgentTool, ToolRegistry
from hospital_bots.langchain_runtime import registry_to_langchain_tools


@unittest.skipUnless(
    importlib.util.find_spec("langchain_core"),
    "LangChain is an optional dependency",
)
class LangChainRuntimeTests(unittest.TestCase):
    def test_registry_tool_keeps_schema_and_dispatches_to_handler(self) -> None:
        registry = ToolRegistry(
            [
                AgentTool(
                    name="lookup",
                    description="Look up one synthetic record.",
                    parameters={
                        "type": "object",
                        "properties": {"record_id": {"type": "string"}},
                        "required": ["record_id"],
                        "additionalProperties": False,
                    },
                    handler=lambda record_id: {"record_id": record_id},
                )
            ]
        )

        (tool,) = registry_to_langchain_tools(registry)

        self.assertEqual(tool.name, "lookup")
        self.assertEqual(tool.args, {"record_id": {"type": "string"}})
        with patch.dict("os.environ", {"LANGSMITH_TRACING": "false"}):
            result = tool.invoke({"record_id": "P1"})
        self.assertEqual(json.loads(result), {"record_id": "P1"})


if __name__ == "__main__":
    unittest.main()
