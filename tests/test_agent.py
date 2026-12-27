import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from hospital_bots.agent import ToolCallingAgent
from hospital_bots.agent_tools import AgentTool, ToolRegistry


class AgentRuntimeTests(unittest.TestCase):
    def test_executes_tool_calls_then_returns_model_answer(self) -> None:
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(
                name="double",
                arguments='{"value":4}',
            ),
        )
        tool_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        refusal=None,
                        tool_calls=[tool_call],
                    )
                )
            ]
        )
        final_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="The result is 8.",
                        refusal=None,
                        tool_calls=None,
                    )
                )
            ]
        )
        captured_messages: list[list[dict[str, object]]] = []

        def create_completion(**kwargs: object) -> SimpleNamespace:
            captured_messages.append(kwargs["messages"])
            return [tool_response, final_response][len(captured_messages) - 1]

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=Mock(side_effect=create_completion))
            )
        )
        tools = ToolRegistry(
            [
                AgentTool(
                    name="double",
                    description="Double an integer.",
                    parameters={
                        "type": "object",
                        "properties": {"value": {"type": "integer"}},
                        "required": ["value"],
                    },
                    handler=lambda value: {"result": value * 2},
                )
            ]
        )
        agent = ToolCallingAgent(
            client,
            model="test-model",
            system_prompt="Use tools.",
            tools=tools,
        )

        answer = agent.ask("Double four.")

        self.assertEqual(answer, "The result is 8.")
        tool_messages = [
            message
            for message in captured_messages[-1]
            if message["role"] == "tool"
        ]
        self.assertEqual(
            json.loads(tool_messages[0]["content"]),
            {"result": 8},
        )
        self.assertEqual(len(agent._history), 2)

    def test_agent_can_chain_structured_and_retrieval_tools(self) -> None:
        def tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
            return SimpleNamespace(
                id=call_id,
                function=SimpleNamespace(name=name, arguments=arguments),
            )

        responses = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            refusal=None,
                            tool_calls=[
                                tool_call(
                                    "call-1",
                                    "find_stays",
                                    '{"diagnosis_terms":["heart"],"min_stay_days":7}',
                                )
                            ],
                        )
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            refusal=None,
                            tool_calls=[
                                tool_call(
                                    "call-2",
                                    "find_notes",
                                    '{"admission_ids":["ADM1"],"query":"heart issues"}',
                                )
                            ],
                        )
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="One matching stay and note were found.",
                            refusal=None,
                            tool_calls=None,
                        )
                    )
                ]
            ),
        ]
        create_completion = Mock(side_effect=responses)
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create_completion)
            )
        )
        tools = ToolRegistry(
            [
                AgentTool(
                    name="find_stays",
                    description="Find stays in SQLite.",
                    parameters={"type": "object", "properties": {}},
                    handler=lambda diagnosis_terms, min_stay_days: [
                        {"admission_id": "ADM1"}
                    ],
                ),
                AgentTool(
                    name="find_notes",
                    description="Find notes for supplied admissions.",
                    parameters={"type": "object", "properties": {}},
                    handler=lambda admission_ids, query: [
                        {"admission_id": admission_ids[0], "text": query}
                    ],
                ),
            ]
        )
        agent = ToolCallingAgent(
            client,
            model="test-model",
            system_prompt="Use structured search before note retrieval.",
            tools=tools,
        )

        answer = agent.ask("Find heart-related stays over a week and their notes.")

        self.assertEqual(answer, "One matching stay and note were found.")
        self.assertEqual(create_completion.call_count, 3)

    def test_empty_question_is_rejected_without_model_call(self) -> None:
        create_completion = Mock()
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create_completion)
            )
        )
        agent = ToolCallingAgent(
            client,
            model="test-model",
            system_prompt="Use tools.",
            tools=ToolRegistry([]),
        )

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            agent.ask("  ")

        create_completion.assert_not_called()


if __name__ == "__main__":
    unittest.main()
