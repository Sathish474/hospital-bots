"""A small OpenAI tool-calling runtime shared by the hospital agents."""

from __future__ import annotations

import json
from typing import Any

from hospital_bots.agent_tools import ToolInvocationError, ToolRegistry


class AgentRuntimeError(RuntimeError):
    """The model response could not be completed as a tool-calling turn."""


class ToolCallingAgent:
    def __init__(
        self,
        client: Any,
        model: str,
        system_prompt: str,
        tools: ToolRegistry,
        max_tool_rounds: int = 8,
        history_turns: int = 6,
    ) -> None:
        if max_tool_rounds < 1:
            raise ValueError("max_tool_rounds must be greater than zero")
        if history_turns < 0:
            raise ValueError("history_turns cannot be negative")
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.tools = tools
        self.max_tool_rounds = max_tool_rounds
        self.history_limit = history_turns * 2
        self._history: list[dict[str, Any]] = []

    def reset(self) -> None:
        self._history.clear()

    def ask(self, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        user_message = {"role": "user", "content": question}
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            *self._history,
            user_message,
        ]

        for tool_round in range(self.max_tool_rounds + 1):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools.definitions,
                tool_choice="auto",
            )
            assistant_message = response.choices[0].message
            tool_calls = assistant_message.tool_calls or []
            if not tool_calls:
                answer = assistant_message.content or assistant_message.refusal
                if not answer:
                    raise AgentRuntimeError(
                        "The model returned neither an answer nor a refusal."
                    )
                self._remember(user_message, {"role": "assistant", "content": answer})
                return answer

            if tool_round == self.max_tool_rounds:
                raise AgentRuntimeError(
                    f"The model exceeded the {self.max_tool_rounds}-round tool limit."
                )

            serialized_calls = [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
                for tool_call in tool_calls
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_message.content,
                    "tool_calls": serialized_calls,
                }
            )

            for tool_call in tool_calls:
                try:
                    result = self.tools.call(
                        tool_call.function.name,
                        tool_call.function.arguments,
                    )
                except (ToolInvocationError, ValueError, FileNotFoundError) as error:
                    result = {"error": str(error)}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=False, allow_nan=False),
                    }
                )

        raise AgentRuntimeError("Agent finished without returning an answer.")

    def _remember(
        self,
        user_message: dict[str, str],
        assistant_message: dict[str, str],
    ) -> None:
        if self.history_limit == 0:
            return
        self._history.extend((user_message, assistant_message))
        self._history = self._history[-self.history_limit :]
