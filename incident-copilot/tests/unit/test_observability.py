"""可观测性最薄的一层：事件 → jsonl 文件 → 还原一次运行。

为什么这层值得单独测：
- 面试里说「可观测」很容易，但评委关心的是 **trace 能不能落地、能不能被下游消费**。
- trace 一旦成为评测的数据源，它的字段就必须稳定（run_id / seq / ts / type / data）。
"""

from __future__ import annotations

import json

from conftest import run
from incident_copilot.agent.events import EventBus, dumps_jsonl
from incident_copilot.agent.llm import LLMResponse, ScriptedLLM, ToolCall
from incident_copilot.agent.loop import AgentConfig, AgentLoop
from incident_copilot.tools.registry import ToolContext, ToolRegistry

USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def _echo_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(
        name="echo",
        description="回显",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    )
    async def echo(ctx: ToolContext, text: str):
        return {"echo": text}

    return reg


def test_bus_auto_run_id_is_unique_and_sink_sees_events_in_order():
    a, b = EventBus(), EventBus()
    assert a.run_id != b.run_id

    seen = []
    a.sink(seen.append)
    a.emit("run_start")
    a.emit("turn_start", turn=1)

    assert [e.seq for e in seen] == [0, 1]
    assert [e.type for e in seen] == ["run_start", "turn_start"]


def test_sink_failure_never_breaks_the_run():
    """可观测性不能反过来把主流程搞挂 —— sink 抛异常必须被吞掉，事件仍在内存里。"""
    bus = EventBus()

    def boom(event):  # noqa: ANN001
        raise RuntimeError("collector down")

    bus.sink(boom)
    bus.emit("run_start")

    assert [e.type for e in bus.events] == ["run_start"]


def test_flush_to_replays_history_kept_by_a_later_sink():
    bus = EventBus()
    bus.emit("run_start")
    bus.emit("run_end")

    replayed = []
    bus.flush_to(replayed.append)
    assert [e.type for e in replayed] == ["run_start", "run_end"]


def test_run_events_jsonl_can_be_replayed_into_a_timeline(tmp_path):
    """端到端：一次真实 run → jsonl → 读回来按 run_id + seq 还原时间线。"""
    llm = ScriptedLLM(
        [
            LLMResponse(
                text=None,
                tool_calls=[ToolCall(id="c1", name="echo", arguments_raw='{"text":"hi"}')],
                finish_reason="tool_calls",
                usage=USAGE,
            ),
            LLMResponse(text="done", tool_calls=[], finish_reason="stop", usage=USAGE),
        ]
    )
    loop = AgentLoop(llm, _echo_registry(), AgentConfig(max_steps=4))

    path = tmp_path / "trace.jsonl"
    bus = EventBus()
    with path.open("w", encoding="utf-8") as fh:
        bus.sink(lambda e: fh.write(dumps_jsonl(e) + "\n"))
    result = run(loop.run("看看 checkout", task_id="inc", bus=bus))

    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]

    # 1) 每个事件都落盘了，且 seq 连续
    assert len(lines) == len(result.events)
    assert [d["seq"] for d in lines] == list(range(len(lines)))
    # 2) run_id 全部一致；外部调用方即使不传 bus 也拿得到可关联的 run 标识
    assert {d["run_id"] for d in lines} == {bus.run_id}
    assert bus.run_id.startswith("inc-")
    # 3) 时间线能还原关键步骤
    types = [d["type"] for d in lines]
    assert types[0] == "run_start"
    assert types[-1] == "run_end"
    assert "tool_execution_end" in types
    run_end = lines[-1]["data"]
    assert run_end["reason"] == "completed"
    # 4) 评测要用的聚合字段在 run_end 上就能拿到，不用重算
    assert run_end["steps"] == 2
    assert run_end["tool_calls"] == 1
    assert "tokens" in run_end and "elapsed_ms" in run_end


def test_failed_run_still_closes_with_run_end_carrying_the_reason():
    """失败的 run 也必须以 run_end + reason 收尾 —— 否则 trace 永远没有终态。"""
    llm = ScriptedLLM([LLMResponse(text=None, tool_calls=[], finish_reason="stop", usage=USAGE)])
    loop = AgentLoop(llm, _echo_registry(), AgentConfig(max_steps=2, empty_response_retries=0))

    result = run(loop.run("x", task_id="t"))
    assert result.stop_reason == "empty_response"
    assert result.events[-1].type == "run_end"
    assert result.events[-1].data["reason"] == "empty_response"
