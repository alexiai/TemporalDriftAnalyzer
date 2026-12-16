"""A scripted stand-in for the chat model, so the graph runs offline, without a key and at no cost."""
from __future__ import annotations

import itertools

from langchain_core.messages import AIMessage

USAGE = {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050}
_ids = itertools.count(1)


def ai(*calls: tuple[str, dict], content: str = "") -> AIMessage:
    """An AIMessage that requests the given (tool name, args) calls."""
    return AIMessage(content=content, usage_metadata=dict(USAGE),
                     tool_calls=[{"name": n, "args": a, "id": f"call_{next(_ids)}", "type": "tool_call"}
                                 for n, a in calls])


class _Structured:
    def __init__(self, parent: "StubLLM", include_raw: bool):
        self.parent, self.include_raw = parent, include_raw

    def invoke(self, messages, *args, **kwargs):
        self.parent.review_inputs.append(messages)
        parsed = self.parent.reviews.pop(0)
        if not self.include_raw:
            return parsed
        return {"raw": AIMessage(content="", usage_metadata=dict(USAGE)), "parsed": parsed, "parsing_error": None}


class StubLLM:
    """bind_tools(...) -> self; with_structured_output(schema) -> object with invoke(); invoke(messages) -> the
    next scripted AIMessage."""
    model = "stub"

    def __init__(self, agent_turns: list[AIMessage], reviews: list | None = None):
        self.agent_turns = list(agent_turns)
        self.reviews = list(reviews or [])
        self.bind_calls: list[dict] = []
        self.agent_inputs: list[list] = []
        self.review_inputs: list[list] = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = [t.name for t in tools]
        self.bind_calls.append(kwargs)
        return self

    def with_structured_output(self, schema, **kwargs):
        return _Structured(self, kwargs.get("include_raw", False))

    def invoke(self, messages, *args, **kwargs) -> AIMessage:
        self.agent_inputs.append(list(messages))
        return self.agent_turns.pop(0)
