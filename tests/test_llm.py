import json

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from architect.common.config import DATA_DIR, Settings
from architect.common.llm import LLMError, ask_structured, build_chat_model, call_model
from architect.docagent.agent import DocumentAgent


class Answer(BaseModel):
    value: int


def _reply(content: str) -> dict:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": content}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
    }


def _model(handler, max_retries=1):
    settings = Settings(api_key="test", max_retries=max_retries)
    return build_chat_model(settings, httpx.MockTransport(handler))


def test_request_matches_the_gemini_api():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=_reply('{"value": 7}'))

    assert ask_structured(_model(handler), "s", "u", Answer, purpose="t").value == 7
    body = json.loads(requests[0].content)
    assert requests[0].url.host == "generativelanguage.googleapis.com"
    assert requests[0].url.path.endswith("/models/gemini-3.1-flash-lite:generateContent")
    assert "key" not in requests[0].url.params
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "JSON schema" in body["systemInstruction"]["parts"][0]["text"]


def test_tool_calls_keep_the_thought_signature():
    """Gemini 3 rejects a follow-up request that drops the signature of its tool call."""
    bodies = []
    call = {"functionCall": {"name": "calculator", "args": {"expression": "1+1"}}}

    def handler(request):
        bodies.append(json.loads(request.content))
        reply = _reply("2")
        if len(bodies) == 1:
            reply["candidates"][0]["content"]["parts"] = [call | {"thoughtSignature": "c2ln"}]
        return httpx.Response(200, json=reply)

    agent = DocumentAgent(_model(handler), DATA_DIR / "expense_policy.md", InMemorySaver())
    assert agent.ask("1+1?", "t").text == "2"
    parts = [part for content in bodies[1]["contents"] for part in content["parts"]]
    assert any(part.get("thoughtSignature") == "c2ln" for part in parts)
    assert any("functionResponse" in part for part in parts)


def test_transient_server_errors_are_retried():
    statuses = iter([503, 429, 200])

    def handler(request):
        return httpx.Response(next(statuses), json=_reply("hi"))

    response = call_model(_model(handler, max_retries=3), [HumanMessage("x")], purpose="t")
    assert response.text == "hi"


@pytest.mark.parametrize("status", [400, 403, 404, 429, 500])
def test_provider_errors_become_llm_error(status):
    error = {"error": {"code": status, "message": "x", "status": "REASON"}}
    model = _model(lambda request: httpx.Response(status, json=error))
    with pytest.raises(LLMError, match=f"HTTP {status} REASON"):
        call_model(model, [HumanMessage("x")], purpose="t")


def test_network_errors_become_llm_error():
    def handler(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(LLMError):
        call_model(_model(handler), [HumanMessage("x")], purpose="t")


def test_invalid_json_is_repaired_once(fake_model):
    replies = iter(["not json", '{"value": 1}'])
    model = fake_model(lambda messages, kwargs: next(replies))
    assert ask_structured(model, "s", "u", Answer, purpose="t").value == 1


def test_repeated_invalid_json_raises(fake_model):
    with pytest.raises(LLMError):
        ask_structured(fake_model(lambda m, k: "{}"), "s", "u", Answer, purpose="t")
