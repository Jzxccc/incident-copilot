"""Agent 循环的单元测试：协议正确性 + 每种终止原因都能被触发。

**没有任何网络请求**：全部用 ScriptedLLM。
"""

from __future__ import annotations

import json

from conftest import run
from incident_copilot.agent.errors import LLMAuthError, LLMRateLimitError, LLMServerError
from incident_copilot.agent.events import EventBus
from incident_copilot.agent.llm import LLMResponse, ScriptedLLM, ToolCall
from incident_copilot.agent.loop import AgentConfig, AgentLoop, StopReason
from incident_copilot.tools.registry import ToolContext, ToolRegistry

USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def call(name: str, args: dict | str | None = None, cid: str = "c1") -> ToolCall:
    raw = args if isinstance(args, str) else json.dumps(args or {})
    return ToolCall(id=cid, name=name, arguments_raw=raw)


def tools_response(*calls: ToolCall, text: str | None = None) -> LLMResponse:
    return LLMResponse(text=text, tool_calls=list(calls), finish_reason="tool_calls", usage=USAGE)


def final_response(text: str = "done") -> LLMResponse:
    return LLMResponse(text=text, tool_calls=[], finish_reason="stop", usage=USAGE)


def make_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(
        name="echo",
        description="回显",
        parameters={
            "type": "object",
            "properties": {"v": {"type": "string"}},
            "required": ["v"],
            "additionalProperties": False,
        },
    )
    async def echo(ctx: ToolContext, v: str):
        return {"v": v}

    return reg


def make_agent(scripts, config: AgentConfig | None = None) -> tuple[AgentLoop, ScriptedLLM, EventBus]:
    llm = ScriptedLLM(scripts=scripts)
    agent = AgentLoop(llm, make_registry(), config or AgentConfig(llm_backoff_base=0.001), system_prompt="sys")
    return agent, llm, EventBus()


# ---------------------------------------------------------------------------
# 协议层：最容易被忽视、上线必 400 的两个约束
# ---------------------------------------------------------------------------


def test_tool_call_ids_pair_one_to_one_in_message_order():
    agent, _, bus = make_agent(
        [
            tools_response(
                call("echo", {"v": "a"}, "a1"),
                call("echo", {"v": "b"}, "b1"),
            ),
            final_response("ok"),
        ]
    )
    result = run(agent.run("hi", bus=bus))
    assert result.completed
    msgs = result.messages

    assistant = next(m for m in msgs if m["role"] == "assistant")
    requested = [tc["id"] for tc in assistant["tool_calls"]]
    returned = [m["tool_call_id"] for m in msgs if m["role"] == "tool"]
    assert requested == ["a1", "b1"] == returned           # 一 一 配对且保序
    # 每条 tool 消息都紧跟（或紧随其后）于 assistant 请求工具的那一轮
    assert msgs.index(assistant) < msgs.index(next(m for m in msgs if m["role"] == "tool"))


def test_every_tool_call_gets_a_result_even_when_invalid():
    """幻觉工具 + 非法参数 + 越权：都必须有 tool 消息，否则下一轮请求直接 400。"""
    agent, _, bus = make_agent(
        [
            tools_response(
                call("no_such_tool", {}, "h1"),
                call("echo", '{"v": ', "h2"),
                call("echo", {"v": "x", "extra": 1}, "h3"),
            ),
            final_response("已根据错误信息调整"),
        ]
    )
    result = run(agent.run("hi", bus=bus))
    assert result.completed
    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["h1", "h2", "h3"]
    assert all(json.loads(m["content"])["ok"] is False for m in tool_msgs)


def test_errors_are_fed_back_and_model_can_recover():
    agent, llm, bus = make_agent(
        [
            tools_response(call("echo", {"v": "x", "extra": 1}, "c1")),
            tools_response(call("echo", {"v": "x"}, "c2")),
            final_response("修复参数后成功"),
        ]
    )
    result = run(agent.run("hi", bus=bus))
    assert result.completed
    assert [r.ok for r in result.tool_results] == [False, True]
    # 第二轮请求里模型能"看到"上一轮的错误内容
    second_request = llm.calls[1]
    assert any(m["role"] == "tool" and "tool_validation" in m["content"] for m in second_request)


def test_truncated_output_is_a_distinct_stop_reason():
    agent, _, bus = make_agent(
        [LLMResponse(text="半截话", tool_calls=[], finish_reason="length", usage=USAGE)]
    )
    result = run(agent.run("hi", bus=bus))
    assert result.stop_reason == StopReason.TRUNCATED
    assert result.steps == 1          # 截断不重试


# ---------------------------------------------------------------------------
# 终止原因：每一条都单独验证
# ---------------------------------------------------------------------------


def test_max_steps_terminates():
    scripts = [tools_response(call("echo", {"v": str(i)}, f"c{i}")) for i in range(10)]
    agent, _, bus = make_agent(scripts, AgentConfig(max_steps=3, max_tool_calls=100))
    result = run(agent.run("hi", bus=bus))
    assert result.stop_reason == StopReason.MAX_STEPS
    assert result.steps == 3


def test_tool_call_budget_terminates_and_still_pairs_ids():
    agent, _, bus = make_agent(
        [tools_response(*[call("echo", {"v": str(i)}, f"c{i}") for i in range(4)])],
        AgentConfig(max_steps=5, max_tool_calls=2),
    )
    result = run(agent.run("hi", bus=bus))
    assert result.stop_reason == StopReason.BUDGET_TOOLS
    # 预算放不下这一批：一条也没执行，但 4 条 tool 消息依然齐全
    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 4
    assert all("budget_exceeded" in m["content"] for m in tool_msgs)


def test_token_budget_terminates():
    agent, _, bus = make_agent(
        [tools_response(call("echo", {"v": "a"})) if i == 0 else final_response() for i in range(5)],
        AgentConfig(max_steps=10, max_tokens=10),
    )
    result = run(agent.run("hi", bus=bus))
    assert result.stop_reason == StopReason.BUDGET_TOKENS


def test_deadline_terminates():
    agent, _, bus = make_agent([final_response()], AgentConfig(max_seconds=0.0))
    result = run(agent.run("hi", bus=bus))
    assert result.stop_reason == StopReason.DEADLINE


def test_empty_response_terminates_after_one_retry():
    agent, llm, bus = make_agent(
        [
            LLMResponse(text="", tool_calls=[], finish_reason="stop", usage=USAGE),
            LLMResponse(text="  ", tool_calls=[], finish_reason="stop", usage=USAGE),
        ]
    )
    result = run(agent.run("hi", bus=bus))
    assert result.stop_reason == StopReason.EMPTY_RESPONSE
    assert len(llm.calls) == 2


def test_llm_non_retryable_error_is_not_retried():
    agent, llm, bus = make_agent([LLMAuthError("bad key")] * 3)
    result = run(agent.run("hi", bus=bus))
    assert result.stop_reason == StopReason.LLM_FAILED
    assert len(llm.calls) == 1
    assert "llm_auth" in (result.error or "")


def test_llm_retryable_error_retries_then_succeeds():
    agent, llm, bus = make_agent([LLMServerError("502"), LLMRateLimitError("429"), final_response("ok")])
    result = run(agent.run("hi", bus=bus))
    assert result.completed
    assert len(llm.calls) == 3
    retries = bus.filter("llm_retry")
    assert len(retries) == 2
    assert [e.data["attempt"] for e in retries] == [1, 2]


def test_llm_retry_respects_wait_seconds_from_server():
    err = LLMRateLimitError("429")
    err.wait_seconds = 0.0
    agent, llm, bus = make_agent([err, final_response("ok")])
    result = run(agent.run("hi", bus=bus))
    assert result.completed


def test_tool_crash_terminates_whole_run_visibly():
    reg = ToolRegistry()

    @reg.tool(
        name="boom",
        description="bug",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    )
    async def boom(ctx: ToolContext):
        raise RuntimeError("boom")

    llm = ScriptedLLM(scripts=[tools_response(call("boom", {}, "c1")), final_response()])
    agent = AgentLoop(llm, reg, AgentConfig())
    result = run(agent.run("hi"))
    assert result.stop_reason == StopReason.TOOL_CRASH
    assert "boom" in (result.error or "")
    # 崩溃也要留一条 tool 消息，保证消息结构仍然合法
    assert [m for m in result.messages if m["role"] == "tool"]


def test_duplicate_identical_calls_are_not_executed_forever():
    """模型原地打转（同工具同参数反复调）→ 第二次之后不再执行，直接催给结论。"""
    reg = ToolRegistry()
    hits = {"n": 0}

    @reg.tool(
        name="probe",
        description="计数",
        parameters={
            "type": "object",
            "properties": {"v": {"type": "string"}},
            "required": ["v"],
            "additionalProperties": False,
        },
    )
    async def probe(ctx: ToolContext, v: str):
        hits["n"] += 1
        return {"v": v}

    loops = [tools_response(call("probe", {"v": "same"}, f"c{i}")) for i in range(5)]
    llm = ScriptedLLM(scripts=loops)
    agent = AgentLoop(llm, reg, AgentConfig(max_steps=5, max_identical_calls=2))
    result = run(agent.run("hi"))
    assert hits["n"] == 2                                   # 只真正执行了 2 次
    assert result.stop_reason in {StopReason.MAX_STEPS, StopReason.INVALID_TOOL_REQUESTS}


# ---------------------------------------------------------------------------
# 事件与统计
# ---------------------------------------------------------------------------


def test_events_form_a_traceable_timeline():
    agent, _, bus = make_agent(
        [
            tools_response(call("echo", {"v": "a"}, "a1"), call("echo", {"v": "b"}, "b1")),
            final_response("ok"),
        ]
    )
    result = run(agent.run("hi", bus=bus))

    types = [e.type for e in bus.events]
    assert types[0] == "run_start" and types[-1] == "run_end"
    assert types.count("tool_execution_end") == 2
    assert types.count("turn_start") == 2
    assert [e.seq for e in bus.events] == list(range(len(bus.events)))   # seq 单调

    end = bus.events[-1]
    assert end.data["reason"] == StopReason.COMPLETED
    assert end.data["tool_calls"] == 2
    assert end.data["steps"] == 2
    assert result.events[-1].type == "run_end"


def test_system_prompt_and_user_message_layout():
    agent, llm, bus = make_agent([final_response()])
    run(agent.run("排查 checkout", bus=bus))
    sent = llm.calls[0]
    assert sent[0] == {"role": "system", "content": "sys"}
    assert sent[-1] == {"role": "user", "content": "排查 checkout"}


def test_usage_is_aggregated_across_turns():
    agent, _, bus = make_agent(
        [tools_response(call("echo", {"v": "a"})), final_response()]
    )
    result = run(agent.run("hi", bus=bus))
    assert result.usage["llm_calls"] == 2
    assert result.usage["total_tokens"] == 30
