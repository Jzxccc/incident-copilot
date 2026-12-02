"""LLM 客户端层的测试：错误翻译必须准确，且不发真实网络请求。

用什么手段：给 AsyncOpenAI 传一个 httpx.MockTransport 的 client，
这样 openai SDK 的**真实异常处理链路**会被触发（401/429/500/超时），
测的是 translate_error 对不对，而不是我编的假异常。
"""

from __future__ import annotations

import json

import httpx
import openai
import pytest

from conftest import run
from incident_copilot.agent.errors import (
    LLMAuthError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMRequestError,
    LLMServerError,
    LLMTimeoutError,
)
from incident_copilot.agent.llm import DeepSeekClient, DeepSeekConfig

API = "https://api.deepseek.com"


def client_with(handler) -> DeepSeekClient:
    transport = httpx.MockTransport(handler)
    http = httpx.AsyncClient(transport=transport, timeout=5.0)
    sdk = openai.AsyncOpenAI(api_key="test-key", base_url=API, http_client=http, max_retries=0)
    return DeepSeekClient(DeepSeekConfig(api_key="test-key", model="deepseek-chat"), client=sdk)


def ok_body(content: str = "hello", tool_calls=None, finish_reason: str = "stop") -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content, "tool_calls": tool_calls or []},
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 3,
            "total_tokens": 15,
            "prompt_cache_hit_tokens": 8,
            "prompt_cache_miss_tokens": 4,
        },
    }


def resp(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=ok_body())


def test_success_parses_text_and_usage():
    client = client_with(resp)
    out = run(client.complete([{"role": "user", "content": "hi"}]))
    assert out.text == "hello"
    assert out.finish_reason == "stop"
    assert client.usage.total_tokens == 15
    assert client.usage.cache_hit_tokens == 8
    assert client.usage.calls == 1


def test_request_payload_shape_for_tool_calling():
    """确认下发给 DeepSeek 的请求字段名与工具 schema 形态正确。"""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json=ok_body(content=None, finish_reason="tool_calls",
            tool_calls=[{
                "id": "call_0",
                "type": "function",
                "function": {"name": "get_service_status", "arguments": '{"service": "checkout-api"}'},
            }]))

    client = client_with(handler)
    tools = [{
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "查询服务状态",
            "parameters": {"type": "object", "properties": {"service": {"type": "string"}}, "required": ["service"]},
        },
    }]
    out = run(client.complete([{"role": "user", "content": "hi"}], tools=tools, max_tokens=256))

    assert captured["model"] == "deepseek-chat"
    assert captured["tools"] == tools
    assert captured["max_tokens"] == 256
    assert out.tool_calls[0].name == "get_service_status"
    assert out.tool_calls[0].arguments_raw == '{"service": "checkout-api"}'
    assert out.tool_calls[0].to_openai()["id"] == "call_0"


def test_tool_messages_round_trip():
    """assistant(tool_calls) + tool 消息必须按原样能再次发出。"""
    seen: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["messages"])
        return httpx.Response(200, json=ok_body(content="final"))

    client = client_with(handler)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "a1", "name": "f", "content": '{"ok": true}'},
    ]
    run(client.complete(messages))
    assert seen[0] == messages


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, LLMAuthError),
        (403, LLMAuthError),
        (429, LLMRateLimitError),
        (500, LLMServerError),
        (503, LLMServerError),
        (400, LLMRequestError),
    ],
)
def test_error_translation(status: int, expected: type):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "x"}})

    client = client_with(handler)
    with pytest.raises(expected) as excinfo:
        run(client.complete([{"role": "user", "content": "hi"}]))
    assert excinfo.value.status_code == status


def test_rate_limit_retry_after_is_read():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "2"}, json={"error": {"message": "slow down"}})

    client = client_with(handler)
    with pytest.raises(LLMRateLimitError) as excinfo:
        run(client.complete([{"role": "user", "content": "hi"}]))
    assert excinfo.value.retryable is True
    assert excinfo.value.wait_seconds == 2.0


def test_timeout_is_classified_as_retryable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = client_with(handler)
    with pytest.raises(LLMTimeoutError) as excinfo:
        run(client.complete([{"role": "user", "content": "hi"}]))
    assert excinfo.value.retryable is True


def test_connection_error_is_classified_as_retryable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = client_with(handler)
    with pytest.raises(LLMConnectionError) as excinfo:
        run(client.complete([{"role": "user", "content": "hi"}]))
    assert excinfo.value.retryable is True


def test_missing_api_key_fails_fast():
    with pytest.raises(LLMAuthError):
        DeepSeekClient(DeepSeekConfig(api_key=""))
