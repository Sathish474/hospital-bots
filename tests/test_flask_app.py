import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

_FLASK_STACK_AVAILABLE = all(
    importlib.util.find_spec(module_name)
    for module_name in ("flask", "langchain_core", "openai", "pinecone")
)


@unittest.skipUnless(_FLASK_STACK_AVAILABLE, "Flask agent dependencies are optional")
class FlaskAppTests(unittest.TestCase):
    def setUp(self) -> None:
        from hospital_bots.flask_app import create_app

        self.app = create_app({"TESTING": True, "SECRET_KEY": "test-secret"})
        self.client = self.app.test_client()

    def test_home_and_config_render_without_exposing_credentials(self) -> None:
        page = self.client.get("/")
        config = self.client.get("/api/config")

        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Hospital Bots", page.data)
        self.assertIn(b"chat-form", page.data)
        self.assertIn(b'data-agent="auto"', page.data)
        self.assertEqual(config.status_code, 200)
        self.assertEqual(config.json["model"], "gpt-4o-mini")
        self.assertEqual(config.json["agents"][0]["id"], "auto")
        self.assertNotIn("api_key", config.json)

    def test_invalid_agent_is_rejected_without_model_call(self) -> None:
        response = self.client.post(
            "/api/chat",
            json={"agent": "unknown", "message": "hello"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json["error"],
            "agent must be auto, admin, or doctor",
        )

    def test_turn_metadata_is_returned_and_saved_to_session_history(self) -> None:
        assistant_tool_call = SimpleNamespace(
            type="ai",
            content="",
            tool_calls=[{"name": "get_admission_metrics"}],
            usage_metadata={"input_tokens": 100, "output_tokens": 8},
        )
        tool_result = SimpleNamespace(type="tool", name="get_admission_metrics")
        final_answer = SimpleNamespace(
            type="ai",
            content="There were 24 admissions.",
            tool_calls=[],
            usage_metadata={"input_tokens": 120, "output_tokens": 12},
        )
        class FakeTurn:
            answer = "There were 24 admissions."
            tools = ["get_admission_metrics"]
            usage = SimpleNamespace(
                input_tokens=220,
                output_tokens=20,
                model_calls=2,
            )
            embedding_queries = 0
            embedding_tokens = 0
            cost = SimpleNamespace(
                chat_usd=0.001,
                embedding_usd=0,
                total_usd=0.001,
            )
            agent_id = "admin"
            route_reason = "User selected admin."

            def assistant_record(self):
                return {
                    "role": "assistant",
                    "content": self.answer,
                    "agent": self.agent_id,
                    "route_reason": self.route_reason,
                    "tools": self.tools,
                    "usage": {"chat_input_tokens": self.usage.input_tokens},
                    "total_usd": str(self.cost.total_usd),
                }

        graph = SimpleNamespace(
            invoke=lambda *_args, **_kwargs: {
                "turn": FakeTurn(),
                "messages_by_agent": {"admin": [assistant_tool_call, tool_result, final_answer]},
            }
        )

        with patch(
            "hospital_bots.flask_app._receptionist_graph",
            return_value=graph,
        ):
            response = self.client.post(
                "/api/chat",
                json={"agent": "admin", "message": "How many admissions?"},
            )

        self.assertEqual(response.status_code, 200)
        assistant_message = response.json["messages"][1]
        self.assertEqual(assistant_message["content"], "There were 24 admissions.")
        self.assertEqual(assistant_message["agent"], "admin")
        self.assertEqual(assistant_message["tools"], ["get_admission_metrics"])
        self.assertEqual(assistant_message["usage"]["chat_input_tokens"], 220)
        self.assertIsNotNone(assistant_message["total_usd"])

        history = self.client.get("/api/history?agent=admin")
        self.assertEqual(len(history.json["messages"]), 2)

    def test_reset_accepts_shared_conversation_mode(self) -> None:
        self.assertEqual(self.client.get("/api/history?agent=auto").json["messages"], [])
        response = self.client.post("/api/reset", json={"agent": "auto"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"ok": True})


if __name__ == "__main__":
    unittest.main()
