"""Test doubles. No test needs an API key or internet access."""

import json
from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

Responder = Callable[[list[BaseMessage], dict[str, Any]], AIMessage | str | dict]


class FakeModel(BaseChatModel):
    """A chat model whose replies come from a function. Records every call it gets."""

    responder: Responder
    calls: list[dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[tool.name for tool in tools], **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append({"messages": messages, **kwargs})
        reply = self.responder(messages, kwargs)
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        if isinstance(reply, str):
            reply = AIMessage(reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.fixture
def fake_model() -> Callable[[Responder], FakeModel]:
    return lambda responder: FakeModel(responder=responder, calls=[])
