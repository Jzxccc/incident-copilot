"""集成测试：真实注册表 + 真实诊断工具 + 故障注入 + 假 LLM。

和 unit 的区别：这里走的是 ``incident_copilot.tools.registry`` 那个全局注册表，
验证 3 个内置工具与循环的端到端配合（也是第 9 天「故障注入测试」的雏形）。
"""

from __future__ import annotations

import json

import pytest

from conftest import run
from incident_copilot.agent.events import EventBus
from incident_copilot.agent.llm import LLMResponse, ScriptedLLM, ToolCall
from incident_copilot.agent.loop import AgentConfig, AgentLoop, StopReason
from incident_copilot.tools.diagnostics import Fault, world
from incident_copilot.tools.registry import registry

USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def call(name: str, args: dict, cid: str) -> ToolCall:
    return ToolCall(id=cid, name=name, arguments_raw=json.dumps(args))


def tools_round(*calls: ToolCall) -> LLMResponse:
    return LLMResponse(text=None, tool_calls=list(calls), finish_reason="tool_calls", usage=USAGE)


def final(text: str = "done") -> LLMResponse:
    return LLMResponse(text=text, tool_calls=[], finish_reason="stop", usage=USAGE)


def agent_for(scripts) -> tuple[AgentLoop, EventBus]:
    return AgentLoop(ScriptedLLM(scripts=scripts), registry, AgentConfig(llm_backoff_base=0.001)), EventBus()


@pytest.fixture(autouse=True)
def _reset_world():
    world.__init__()
    yield
    world.__init__()


@pytest.fixture(autouse=True)
def _fast_tool_timeout(monkeypatch):
    """把内置工具的 3s 超时压到 200ms，让超时用例跑得快、断言有明确上界。"""
    for spec in registry.specs():
        monkeypatch.setattr(spec, "timeout_ms", 200)
    yield


def test_diagnostics_flow_end_to_end():
    agent, bus = agent_for(
        [
            tools_round(
                call("get_service_status", {"service": "checkout-api"}, "c1"),
                call("get_recent_errors", {"service": "checkout-api", "limit": 2}, "c2"),
                call("get_metric_summary", {"service": "checkout-api", "metrics": ["error_rate"]}, "c3"),
            ),
            final("checkout-api 错误率 0.12，依赖 payment-api 超时"),
        ]
    )
    result = run(agent.run("排查 checkout-api", bus=bus))
    assert result.completed
    assert result.tool_calls == 3
    assert [r.name for r in result.tool_results] == [
        "get_service_status",
        "get_recent_errors",
        "get_metric_summary",
    ]
    assert all(r.ok for r in result.tool_results)
    # 证据真的进了上下文
    tool_contents = [m["content"] for m in result.messages if m["role"] == "tool"]
    assert any("degraded" in c for c in tool_contents)
    assert any("upstream timeout" in c for c in tool_contents)


def test_partial_metric_miss_is_not_an_error():
    agent, bus = agent_for(
        [
            tools_round(call("get_metric_summary", {"service": "payment-api", "metrics": ["qps", "error_rate"]}, "c1")),
            final(),
        ]
    )
    result = run(agent.run("payment-api 指标", bus=bus))
    body = json.loads(result.messages[-2]["content"])
    assert body["ok"] is True
    assert set(body["data"]["metrics"]) == {"error_rate"}
    assert body["data"]["missing_metrics"] == ["qps"]


def test_injected_timeout_is_reported_and_bounded():
    world.faults["get_service_status"] = Fault("timeout")
    agent, bus = agent_for(
        [
            tools_round(call("get_service_status", {"service": "checkout-api"}, "c1")),
            final("已知：status 查询超时"),
        ]
    )
    result = run(agent.run("排查", bus=bus))
    assert result.completed
    res = result.tool_results[0]
    assert not res.ok and res.error_code == "tool_timeout"
    assert res.attempts == 1
    assert result.elapsed_ms < 1500          # 被工具超时截断，没有真等注入的 10s


def test_injected_retryable_fault_recovers_within_limit():
    world.faults["get_recent_errors"] = Fault("retryable", times=1)
    agent, bus = agent_for(
        [
            tools_round(call("get_recent_errors", {"service": "checkout-api"}, "c1")),
            final(),
        ]
    )
    result = run(agent.run("排查", bus=bus))
    # get_recent_errors 默认 max_retries=0，可重试错误也不重试（策略由工具声明决定）
    assert result.tool_results[0].attempts == 1
    assert result.tool_results[0].error_code == "tool_execution"


def test_injected_crash_kills_run_and_is_logged():
    world.faults["get_recent_errors"] = Fault("crash")
    agent, bus = agent_for(
        [
            tools_round(call("get_recent_errors", {"service": "checkout-api"}, "c1")),
            final(),
        ]
    )
    result = run(agent.run("排查", bus=bus))
    assert result.stop_reason == StopReason.TOOL_CRASH
    assert bus.filter("tool_batch_end")[-1].data.get("crashed")


def test_model_only_receives_fixed_tools_not_new_ones():
    """工具集是白名单：模型不可能调用未注册的工具，哪怕它编得再像真的。"""
    agent, bus = agent_for(
        [tools_round(call("restart_service", {"service": "checkout-api"}, "c1")), final()]
    )
    result = run(agent.run("重启 checkout", bus=bus))
    body = json.loads(result.messages[-2]["content"])
    assert body["error"]["code"] == "tool_not_found"
    assert "restart_service" not in registry.names()
