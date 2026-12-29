from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hospital_bots.receptionist import RouteDecision, build_receptionist_graph


def _raw_router_message():
    return SimpleNamespace(
        type="ai",
        content="",
        usage_metadata={"input_tokens": 40, "output_tokens": 6},
    )


class FakeRouter:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return {
            "parsed": self.decision,
            "raw": _raw_router_message(),
            "parsing_error": None,
        }


class ReceptionistGraphTests(unittest.TestCase):
    def test_auto_routes_to_admin_and_passes_router_usage(self):
        decision = RouteDecision(route="admin", reason="Aggregate operations metric.")
        router = FakeRouter(decision)
        admin_turn = SimpleNamespace(all_messages=["admin history"])

        with patch(
            "hospital_bots.receptionist.run_agent_turn",
            return_value=admin_turn,
        ) as run_agent:
            graph = build_receptionist_graph(
                admin_graph="admin-graph",
                doctor_resources=lambda: self.fail("Doctor resources should stay lazy."),
                model="test-model",
                router_model=router,
            )
            result = graph.invoke(
                {
                    "route_mode": "auto",
                    "prompt": "Admissions by department?",
                    "conversation_id": "conversation-1",
                    "messages_by_agent": {"admin": ["prior admin state"]},
                }
            )

        self.assertEqual(result["agent_id"], "admin")
        self.assertEqual(result["messages_by_agent"]["admin"], ["admin history"])
        self.assertEqual(run_agent.call_args.kwargs["graph"], "admin-graph")
        self.assertEqual(
            run_agent.call_args.kwargs["model_messages"],
            ["prior admin state"],
        )
        self.assertEqual(
            run_agent.call_args.kwargs["additional_usage_messages"][0].usage_metadata[
                "input_tokens"
            ],
            40,
        )

    def test_cohort_search_with_notes_routes_to_doctor(self):
        router = FakeRouter(
            RouteDecision(route="doctor", reason="Patient-specific question.")
        )
        doctor_resources = ("doctor-graph", "vector-search")

        with patch(
            "hospital_bots.receptionist.run_agent_turn",
            return_value=SimpleNamespace(all_messages=["doctor history"]),
        ) as run_agent:
            graph = build_receptionist_graph(
                admin_graph="admin-graph",
                doctor_resources=lambda: doctor_resources,
                model="test-model",
                router_model=router,
            )
            result = graph.invoke(
                {
                    "route_mode": "auto",
                    "prompt": (
                        "Find heart-related admissions that stayed longer than "
                        "7 days and summarize their notes."
                    ),
                    "conversation_id": "conversation-2",
                }
            )

        self.assertEqual(result["agent_id"], "doctor")
        self.assertEqual(run_agent.call_args.kwargs["graph"], "doctor-graph")
        self.assertEqual(
            run_agent.call_args.kwargs["vector_search"],
            "vector-search",
        )

    def test_router_usage_is_included_in_agent_turn_cost(self):
        router = FakeRouter(
            RouteDecision(route="admin", reason="Aggregate operations metric.")
        )
        final_message = SimpleNamespace(
            type="ai",
            content="There were 12 admissions.",
            tool_calls=[],
            usage_metadata={"input_tokens": 100, "output_tokens": 10},
        )

        class FakeAdminGraph:
            def invoke(self, state, config):
                del config
                return {"messages": [*state["messages"], final_message]}

        graph = build_receptionist_graph(
            admin_graph=FakeAdminGraph(),
            doctor_resources=lambda: self.fail("Doctor resources should stay lazy."),
            model="gpt-4o-mini",
            router_model=router,
        )

        result = graph.invoke(
            {
                "route_mode": "auto",
                "prompt": "How many admissions?",
                "conversation_id": "conversation-usage",
            }
        )

        self.assertEqual(result["turn"].usage.input_tokens, 140)
        self.assertEqual(result["turn"].usage.output_tokens, 16)
        self.assertEqual(result["turn"].usage.model_calls, 2)
        self.assertIsNotNone(result["turn"].cost.total_usd)

    def test_ambiguous_request_returns_clarification_without_agent_call(self):
        router = FakeRouter(
            RouteDecision(
                route="clarify",
                reason="The request combines both specialties.",
                clarification_question="Should I start with admin reporting or patient records?",
            )
        )

        with patch("hospital_bots.receptionist.run_agent_turn") as run_agent:
            graph = build_receptionist_graph(
                admin_graph="admin-graph",
                doctor_resources=lambda: self.fail("Doctor resources should stay lazy."),
                model="test-model",
                router_model=router,
            )
            result = graph.invoke(
                {
                    "route_mode": "auto",
                    "prompt": "Show department admissions and a patient's notes.",
                }
            )

        self.assertEqual(result["agent_id"], "receptionist")
        self.assertEqual(
            result["turn"].answer,
            "Should I start with admin reporting or patient records?",
        )
        self.assertEqual(result["turn"].usage.input_tokens, 40)
        run_agent.assert_not_called()

    def test_explicit_mode_bypasses_router(self):
        router = FakeRouter(
            RouteDecision(route="doctor", reason="Should not be used.")
        )
        with patch(
            "hospital_bots.receptionist.run_agent_turn",
            return_value=SimpleNamespace(all_messages=["admin history"]),
        ) as run_agent:
            graph = build_receptionist_graph(
                admin_graph="admin-graph",
                doctor_resources=lambda: self.fail("Doctor resources should stay lazy."),
                model="test-model",
                router_model=router,
            )
            result = graph.invoke(
                {
                    "route_mode": "admin",
                    "prompt": "Admin-only prompt.",
                }
            )

        self.assertEqual(router.calls, [])
        self.assertEqual(result["agent_id"], "admin")
        self.assertEqual(run_agent.call_args.kwargs["additional_usage_messages"], [])

    def test_invalid_mode_is_rejected(self):
        graph = build_receptionist_graph(
            admin_graph="admin-graph",
            doctor_resources=lambda: self.fail("No agent should run."),
            model="test-model",
            router_model=FakeRouter(
                RouteDecision(route="admin", reason="unused")
            ),
        )

        with self.assertRaisesRegex(ValueError, "route_mode must be"):
            graph.invoke({"route_mode": "unknown", "prompt": "Question"})


if __name__ == "__main__":
    unittest.main()
