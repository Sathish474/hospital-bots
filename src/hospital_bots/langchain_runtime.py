"""LangChain adapters for the existing hospital-agent tool registries."""

from __future__ import annotations

import json
from typing import Any

from hospital_bots.agent_tools import ToolRegistry


def registry_to_langchain_tools(registry: ToolRegistry) -> list[Any]:
    """Adapt the registry's JSON-schema tools to LangChain StructuredTools."""
    try:
        from langchain_core.tools import StructuredTool
    except ImportError as error:
        raise RuntimeError(
            'Install the chat UI dependencies with: '
            'python -m pip install -e ".[agent-ui]"'
        ) from error

    tools = []
    for definition in registry.definitions:
        function = definition["function"]
        tool_name = function["name"]

        def invoke(_tool_name: str = tool_name, **arguments: Any) -> str:
            result = registry.call(_tool_name, arguments)
            return json.dumps(result, ensure_ascii=False, allow_nan=False)

        tools.append(
            StructuredTool.from_function(
                func=invoke,
                name=tool_name,
                description=function["description"],
                args_schema=function["parameters"],
                infer_schema=False,
            )
        )
    return tools


def build_langchain_agent(
    registry: ToolRegistry,
    system_prompt: str,
    model: str,
    name: str,
) -> Any:
    """Create a LangChain v1 tool-calling agent using the supplied registry."""
    try:
        from langchain.agents import create_agent
        from langchain_openai import ChatOpenAI
    except ImportError as error:
        raise RuntimeError(
            'Install the chat UI dependencies with: '
            'python -m pip install -e ".[agent-ui]"'
        ) from error

    return create_agent(
        model=ChatOpenAI(model=model, temperature=0),
        tools=registry_to_langchain_tools(registry),
        system_prompt=system_prompt,
        name=name,
    )
