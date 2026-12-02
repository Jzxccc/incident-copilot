"""简单版的测试：6 个用例，对应四个能力。

    python -m pytest      （在 incident-copilot-simple 目录下）
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import agent  # noqa: E402


class FixedClient:
    """用脚本回放模型回复，记录每次请求的消息。"""
    def __init__(self, messages):
        self.messages = list(messages)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(message=self.messages.pop(0))])


def tool_call(i, name, args):
    return SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))


# ---------------------------------------------------------------------------
# 1. 模型调用 + 循环：没有工具调用就直接返回文本
# ---------------------------------------------------------------------------


def test_loop_returns_text_when_no_tool_calls():
    client = FixedClient([SimpleNamespace(tool_calls=None, content="答案")])
    assert asyncio.run(agent.run_agent(client, "问题")) == "答案"


# ---------------------------------------------------------------------------
# 2. Tool Calling：模型调一次工具，结果被放回消息里
# ---------------------------------------------------------------------------


def assert_pairing_in(messages):
    """请求里最后一条 assistant(tool_calls) 与随后的 tool 消息必须一一配对。"""
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    assistant = messages[last]
    tool_msgs = [m for m in messages[last + 1 :] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == [tc["id"] for tc in assistant["tool_calls"]]


def assert_pairing(client):
    """第二次请求里必须同时有 assistant(tool_calls) 和配对好的 tool 消息。"""
    assert_pairing_in(client.calls[1])


def test_tool_result_is_appended_and_model_is_called_again():
    message_dump = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_service_status", "arguments": '{"service": "checkout-api"}'},
            }
        ],
    }
    client = FixedClient(
        [
            SimpleNamespace(
                tool_calls=[tool_call(1, "get_service_status", {"service": "checkout-api"})],
                content=None,
                model_dump=lambda exclude_none=True: message_dump,
            ),
            SimpleNamespace(tool_calls=None, content="结论"),
        ]
    )
    assert asyncio.run(agent.run_agent(client, "排查 checkout")) == "结论"

    assert_pairing(client)
    tool_msg = [m for m in client.calls[1] if m["role"] == "tool"][0]
    assert "degraded" in tool_msg["content"]


# ---------------------------------------------------------------------------
# 3. 错误也是消息：未知服务不抛异常，而是回喂给模型
# ---------------------------------------------------------------------------


def test_unknown_service_is_fed_back_as_error():
    out = json.loads(agent.run_tool("get_service_status", {"service": "nope"}))
    assert out["ok"] is False
    assert "未知服务" in out["error"]


def test_unknown_tool_is_fed_back_as_error():
    out = json.loads(agent.run_tool("restart_service", {"service": "checkout-api"}))
    assert out["ok"] is False


# ---------------------------------------------------------------------------
# 4. 循环必须能停：步数用完就明确失败
# ---------------------------------------------------------------------------


def test_stops_after_max_steps():
    looping = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_service_status", "arguments": '{"service": "checkout-api"}'},
            }
        ],
    }

    def same():
        return SimpleNamespace(
            tool_calls=[tool_call(1, "get_service_status", {"service": "checkout-api"})],
            content=None,
            model_dump=lambda exclude_none=True: looping,
        )

    client = FixedClient([same() for _ in range(10)])
    answer = asyncio.run(agent.run_agent(client, "排查", max_steps=3))
    assert "超过最大步数" in answer
    assert len(client.calls) == 3
    # 每次请求里，tool 消息数量都等于本轮 assistant 请求的工具数量（没有"孤儿" tool_call）
    for request in client.calls[1:]:
        assert_pairing_in(request)


# ---------------------------------------------------------------------------
# 5. 基础 RAG：检索带来源，且能检索到对应文档
# ---------------------------------------------------------------------------


def test_search_docs_returns_source_and_relevant_doc():
    hits = agent.search_docs("postgres query timeout", top_k=2)
    assert hits
    assert hits[0]["source"] == "doc/payment-timeout.md"
    assert all({"source", "text"} <= set(h) for h in hits)
    assert agent.search_docs("完全无关的内容xyz") == []
