"""工具注册与安全执行的单元测试。

覆盖计划第 十 节要求的 5 个测试 + Tool Calling 其余易错点：
    正常执行 / 超时不重试 / 可重试错误最多 3 次 / 不可重试不重调 / 超限明确失败
    幻觉工具名 / 参数校验 / JSON 解析失败 / 越权 / 结果截断 / 并行保序 / 同键串行 / 未知异常穿透
"""

from __future__ import annotations

import asyncio
import json

import pytest

from conftest import run
from incident_copilot.agent.errors import (
    ToolExecutionError,
    ToolPermissionError,
    ToolTimeoutError,
    ToolValidationError,
)
from incident_copilot.agent.llm import ToolCall
from incident_copilot.tools.registry import (
    ToolContext,
    ToolRegistry,
    execute_many,
    execute_one,
)

CTX = ToolContext(task_id="t1", granted_permissions=frozenset({"diagnostics:read"}))


def call(name: str, args: dict | str | None = None, cid: str = "c1") -> ToolCall:
    raw = args if isinstance(args, str) else json.dumps(args or {})
    return ToolCall(id=cid, name=name, arguments_raw=raw)


# 一个干净的最小注册表，避免依赖 diagnostics 的全局状态
def make_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(
        name="ok_tool",
        description="返回入参",
        parameters={
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "additionalProperties": False,
        },
    )
    async def ok_tool(ctx: ToolContext, x: int):
        return {"x": x}

    return reg


# ---------------------------------------------------------------------------
# 1. 正常执行
# ---------------------------------------------------------------------------


def test_normal_execution_succeeds():
    reg = make_registry()
    res = run(execute_one(reg, call("ok_tool", {"x": 1}), ctx=CTX))
    assert res.ok
    assert json.loads(res.content) == {"ok": True, "data": {"x": 1}}
    assert res.attempts == 1


# ---------------------------------------------------------------------------
# 2. 超时：不重试（notes 2.2 的分水岭）
# ---------------------------------------------------------------------------


def test_timeout_is_not_retried():
    reg = ToolRegistry()
    hits = {"n": 0}

    @reg.tool(
        name="slow",
        description="慢工具",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        timeout_ms=50,
    )
    async def slow(ctx: ToolContext):
        hits["n"] += 1
        await asyncio.sleep(5)

    res = run(execute_one(reg, call("slow"), ctx=CTX))
    assert not res.ok
    assert res.error_code == ToolTimeoutError.code
    assert res.attempts == 1          # 关键：超时不重试
    assert hits["n"] == 1             # 真实实现只被调用一次


# ---------------------------------------------------------------------------
# 3. 可重试错误最多 3 次
# ---------------------------------------------------------------------------


def test_retryable_error_retries_at_most_3_times():
    reg = ToolRegistry()
    hits = {"n": 0}

    @reg.tool(
        name="flaky",
        description="一直 503",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        max_retries=2,   # 1 + 2 = 3 次
    )
    async def flaky(ctx: ToolContext):
        hits["n"] += 1
        err = ToolExecutionError("上游 503", status_code=503)
        err.retryable = True
        raise err

    res = run(execute_one(reg, call("flaky"), ctx=CTX))
    assert not res.ok
    assert hits["n"] == 3
    assert res.attempts == 3


def test_retryable_error_succeeds_on_second_attempt():
    reg = ToolRegistry()
    hits = {"n": 0}

    @reg.tool(
        name="flaky_once",
        description="第一次失败，第二次成功",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        max_retries=2,
    )
    async def flaky_once(ctx: ToolContext):
        hits["n"] += 1
        if hits["n"] == 1:
            err = ToolExecutionError("上游 503", status_code=503)
            err.retryable = True
            raise err
        return {"ok_at": hits["n"]}

    res = run(execute_one(reg, call("flaky_once"), ctx=CTX))
    assert res.ok and res.attempts == 2


# ---------------------------------------------------------------------------
# 4. 不可重试错误不会被重复调用
# ---------------------------------------------------------------------------


def test_non_retryable_error_not_retried():
    reg = ToolRegistry()
    hits = {"n": 0}

    @reg.tool(
        name="reject",
        description="权限类拒绝",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        max_retries=3,
    )
    async def reject(ctx: ToolContext):
        hits["n"] += 1
        raise ToolExecutionError("业务规则拒绝", status_code=409)

    res = run(execute_one(reg, call("reject"), ctx=CTX))
    assert not res.ok
    assert hits["n"] == 1
    assert res.attempts == 1


# ---------------------------------------------------------------------------
# 5. 超限后明确失败（既不是静默成功，也不是抛未捕获异常）
# ---------------------------------------------------------------------------


def test_exhausted_attempts_fail_explicitly():
    reg = ToolRegistry()

    @reg.tool(
        name="always_503",
        description="永远 503",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        max_retries=1,
    )
    async def always_503(ctx: ToolContext):
        err = ToolExecutionError("上游 503", status_code=503)
        err.retryable = True
        raise err

    res = run(execute_one(reg, call("always_503"), ctx=CTX))
    payload = json.loads(res.content)
    assert res.ok is False
    assert payload["error"]["code"] == ToolExecutionError.code
    assert res.attempts == 2


# ---------------------------------------------------------------------------
# 其余易错点
# ---------------------------------------------------------------------------


def test_hallucinated_tool_name_is_recoverable_error():
    reg = make_registry()
    res = run(execute_one(reg, call("delete_database", {"x": 1}), ctx=CTX))
    assert not res.ok
    payload = json.loads(res.content)
    assert payload["error"]["code"] == "tool_not_found"
    # 把可用工具清单回喂，模型下一轮就能自我纠正
    assert payload["error"]["available_tools"] == ["ok_tool"]


def test_validation_error_feeds_back_message():
    reg = make_registry()
    res = run(execute_one(reg, call("ok_tool", {"x": "not-an-int"}), ctx=CTX))
    assert not res.ok
    payload = json.loads(res.content)
    assert payload["error"]["code"] == ToolValidationError.code
    assert "x" in payload["error"]["message"]


def test_extra_argument_rejected():
    reg = make_registry()
    res = run(execute_one(reg, call("ok_tool", {"x": 1, "y": 2}), ctx=CTX))
    assert not res.ok
    assert json.loads(res.content)["error"]["code"] == ToolValidationError.code


def test_malformed_json_arguments():
    reg = make_registry()
    res = run(execute_one(reg, call("ok_tool", '{"x": 1'), ctx=CTX))
    assert not res.ok
    assert json.loads(res.content)["error"]["code"] == ToolValidationError.code


def test_permission_denied_before_parsing():
    reg = ToolRegistry()
    hits = {"n": 0}

    @reg.tool(
        name="admin_tool",
        description="需要更高权限",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        permission="diagnostics:admin",
    )
    async def admin_tool(ctx: ToolContext):
        hits["n"] += 1
        return None

    # 参数甚至是非法的：越权应在校验前被拦
    res = run(execute_one(reg, call("admin_tool", "not-json"), ctx=CTX))
    assert not res.ok
    assert json.loads(res.content)["error"]["code"] == ToolPermissionError.code
    assert hits["n"] == 0


def test_large_result_is_truncated():
    reg = ToolRegistry()

    @reg.tool(
        name="big",
        description="返回大结果",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        result_max_chars=100,
    )
    async def big(ctx: ToolContext):
        return {"blob": "x" * 5000}

    res = run(execute_one(reg, call("big"), ctx=CTX))
    assert res.ok
    payload = json.loads(res.content)
    assert payload["truncated"] is True
    assert payload["original_chars"] > 5000
    assert len(payload["preview"]) <= 100


def test_parallel_calls_are_present_in_order_and_actually_parallel():
    reg = ToolRegistry()

    @reg.tool(
        name="sleepy",
        description="睡一下",
        parameters={
            "type": "object",
            "properties": {"ms": {"type": "integer"}},
            "required": ["ms"],
            "additionalProperties": False,
        },
        timeout_ms=3000,
    )
    async def sleepy(ctx: ToolContext, ms: int):
        await asyncio.sleep(ms / 1000)
        return {"ms": ms}

    calls = [call("sleepy", {"ms": 200}, cid=f"c{i}") for i in range(3)]
    import time

    t0 = time.perf_counter()
    results = run(execute_many(reg, calls, ctx=CTX, max_concurrency=4))
    took = time.perf_counter() - t0

    assert [r.call_id for r in results] == ["c0", "c1", "c2"]     # 保序
    assert all(r.ok for r in results)
    assert took < 0.55, f"应并行执行，实际耗时 {took:.2f}s"


def test_concurrency_cap_is_respected():
    reg = ToolRegistry()
    state = {"now": 0, "peak": 0}

    @reg.tool(
        name="tracked",
        description="记录并发峰值",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        timeout_ms=3000,
    )
    async def tracked(ctx: ToolContext):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.05)
        state["now"] -= 1
        return {"ok": True}

    calls = [call("tracked", {}, cid=f"c{i}") for i in range(6)]
    run(execute_many(reg, calls, ctx=CTX, max_concurrency=2))
    assert state["peak"] == 2


def test_serialize_key_forces_sequential_execution():
    reg = ToolRegistry()
    state = {"now": 0, "peak": 0}

    @reg.tool(
        name="writey",
        description="对同一资源必须串行",
        parameters={
            "type": "object",
            "properties": {"resource": {"type": "string"}},
            "required": ["resource"],
            "additionalProperties": False,
        },
        serialize_key="{resource}",
        timeout_ms=3000,
    )
    async def writey(ctx: ToolContext, resource: str):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.05)
        state["now"] -= 1
        return {"resource": resource}

    calls = [call("writey", {"resource": "db1"}, cid=f"c{i}") for i in range(3)]
    run(execute_many(reg, calls, ctx=CTX, max_concurrency=4))
    assert state["peak"] == 1


def test_unknown_exception_propagates_instead_of_faked():
    reg = ToolRegistry()

    @reg.tool(
        name="boom",
        description="代码 bug",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    )
    async def boom(ctx: ToolContext):
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError):
        run(execute_one(reg, call("boom"), ctx=CTX))


def test_tool_must_be_async():
    reg = ToolRegistry()
    with pytest.raises(TypeError):

        @reg.tool(
            name="sync_tool",
            description="同步函数不允许",
            parameters={"type": "object", "properties": {}},
        )
        def sync_tool(ctx):  # pragma: no cover
            return 1


def test_builtin_tools_are_registered_read_only():
    from incident_copilot.tools.registry import registry

    specs = {s.name: s for s in registry.specs()}
    assert {"get_service_status", "get_recent_errors", "get_metric_summary"} <= set(specs)
    assert all(s.read_only for s in specs.values())
    # 下发给模型的 schema 形态必须是 tools 数组的元素
    for item in registry.to_openai():
        assert item["type"] == "function"
        assert set(item["function"]) == {"name", "description", "parameters"}
