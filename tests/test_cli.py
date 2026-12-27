import unittest
from io import StringIO

from hospital_bots.cli import build_parser, run_chat


class FakeAgent:
    def __init__(self) -> None:
        self.questions: list[str] = []
        self.reset_count = 0

    def ask(self, question: str) -> str:
        self.questions.append(question)
        return f"Answer to {question}"

    def reset(self) -> None:
        self.reset_count += 1


class CliTests(unittest.TestCase):
    def test_parser_selects_each_agent(self) -> None:
        parser = build_parser()
        self.assertEqual(parser.parse_args([]).agent, "doctor")
        self.assertEqual(parser.parse_args(["--agent", "admin"]).agent, "admin")

    def test_chat_loop_handles_reset_and_exit(self) -> None:
        agent = FakeAgent()
        prompts = iter(["hello", "/reset", "another question", "/exit"])
        output = StringIO()

        run_chat(
            agent,
            "HospitalDoctorAgent",
            input_fn=lambda _: next(prompts),
            output_fn=lambda text: print(text, file=output),
        )

        self.assertEqual(
            agent.questions,
            ["hello", "another question"],
        )
        self.assertEqual(agent.reset_count, 1)
        self.assertIn("Answer to hello", output.getvalue())
        self.assertIn("Chat history cleared.", output.getvalue())


if __name__ == "__main__":
    unittest.main()
