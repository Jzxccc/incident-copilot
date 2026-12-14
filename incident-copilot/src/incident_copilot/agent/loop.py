"""Agent 循环：Tool Calling 的「生产级」另一半。

一个 while 循环能跑通 demo，但要成为 Runtime 还差这些（每一条都能对应到面经题）：

    ┌── 循环不变式 ────────────────────────────────────────────────┐
    │ 每轮模型回复的 tool_calls，**必须每一个都有对应的 tool 消息**   │
    │ 否则下一轮请求直接 400。缺一个也不行，多一个也不行。           │
    └──────────────────────────────────────────────────────────────┘

1. 上下文结构：assistant(tool_calls) + 按 id 配对的 tool 消息。
2. 并行 tool calls：一次回复可能带多个调用，顺序保序、并发有上限。
3. 预算：最大步数 / 总耗时 / 工具调用次数 / token —— 任一耗尽都是**明确的终止原因**。
4. 终止原因是**可枚举的枚举**，而不是「循环结束」四个字。
5. 失败降级：可回喂的失败 → 回喂；不可回喂 → 记入 ``failed`` 并计入预算；未知异常 → 终止。
6. 重复调用护栏：同一工具 + 同一参数同一轮出现 N 次 → 只执行一份、其余回喂说明。
7. LLM 层重试：只对 retryable 的错误退避重试，且**每次重试都记事件**。
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..tools.registry import (
    ToolCallResult,
    ToolContext,
    ToolRegistry,
    execute_many,
)
from .errors import AgentBudgetExceeded, ConversationalError, LLMTimeoutError
from .events import EventBus
from .llm import LLMClient, LLMResponse, ToolCall

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AgentConfig:
    max_steps: int = 8                 # LLM 调用轮数上限
    max_seconds: float = 60.0          # 整次运行墙钟预算
    max_tool_calls: int = 12           # 工具调用次数上限（含并行）
    max_tokens: int = 60_000           # 累计 token 预算
    max_completion_tokens: int = 1024  # 单轮输出上限（DeepSeek 默认 4K，够用即可）
    max_tool_concurrency: int = 4      # 并行工具上限
    llm_max_attempts: int = 3          # LLM 调用最多尝试次数
    llm_backoff_base: float = 0.5
    llm_backoff_cap: float = 8.0
    max_identical_calls: int = 2       # 同一工具+同一参数最多执行几次（防原地打转）
    empty_response_retries: int = 1    # 既无文本又无工具调用时，重问一次


# ---------------------------------------------------------------------------
# 终止原因
# ---------------------------------------------------------------------------


class StopReason:
    COMPLETED = "completed"          # 模型给出最终答案
    MAX_STEPS = "max_steps"          # 轮数耗尽
    DEADLINE = "deadline"            # 总耗时耗尽
    BUDGET_TOKENS = "budget_tokens"  # token 预算耗尽
    BUDGET_TOOLS = "budget_tools"    # 工具调用预算耗尽
    TRUNCATED = "truncated"          # 输出被 max_tokens 截断且无工具调用
    EMPTY_RESPONSE = "empty_response"
    LLM_FAILED = "llm_failed"        # LLM 不可用（重试后仍失败 / 不可重试错误）
    TOOL_CRASH = "tool_crash"        # 工具抛出未预期异常
    INVALID_TOOL_REQUESTS = "invalid_tool_requests"  # 模型持续给不合法的工具调用


TERMINAL = {
    StopReason.COMPLETED,
    StopReason.MAX_STEPS,
    StopReason.DEADLINE,
    StopReason.BUDGET_TOKENS,
    StopReason.BUDGET_TOOLS,
    StopReason.TRUNCATED,
    StopReason.EMPTY_RESPONSE,
    StopReason.LLM_FAILED,
    StopReason.TOOL_CRASH,
    StopReason.INVALID_TOOL_REQUESTS,
}


# ---------------------------------------------------------------------------
# 结果
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ToolTrace:
    turn: int
    name: str
    call_id: str
    ok: bool
    attempts: int
    latency_ms: float
    arguments: str
    error_code: str | None = None


@dataclass(slots=True)
class RunResult:
    text: str
    stop_reason: str
    steps: int
    tool_calls: int
    tokens: int
    elapsed_ms: float
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[ToolCallResult] = field(default_factory=list)
    events: list[Any] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    error: str | None = None

    @property
    def completed(self) -> bool:
        return self.stop_reason == StopReason.COMPLETED

    def summary(self) -> str:
        return (
            f"stop={self.stop_reason} steps={self.steps} "
            f"tool_calls={self.tool_calls} tokens={self.tokens} elapsed={self.elapsed_ms:.0f}ms"
        )


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------


def _assistant_message(resp: LLMResponse) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": resp.text or ""}
    if resp.tool_calls:
        msg["tool_calls"] = [tc.to_openai() for tc in resp.tool_calls]
    return msg


def _tool_message(call_id: str, name: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


def _normalize_calls(resp: LLMResponse) -> list[ToolCall]:
    """补齐缺失的 call id —— 协议要求 id 非空且唯一，个别服务端偶尔给空 id。"""
    out: list[ToolCall] = []
    for i, tc in enumerate(resp.tool_calls):
        if not tc.id:
            tc = ToolCall(id=f"call_{i}", name=tc.name, arguments_raw=tc.arguments_raw, arguments_error=tc.arguments_error)
        out.append(tc)
    return out


class AgentLoop:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        config: AgentConfig | None = None,
        *,
        system_prompt: str = "",
        permissions: frozenset[str] = frozenset({"diagnostics:read"}),
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.config = config or AgentConfig()
        self.system_prompt = system_prompt
        # 权限是**运行时授予**的，不是写死在循环里的：不同任务可以给不同的工具子集
        self.permissions = permissions

    # -- 对外入口 -----------------------------------------------------------

    async def run(
        self,
        task: str,
        *,
        task_id: str = "demo",
        extra_messages: Sequence[dict[str, Any]] = (),
        bus: EventBus | None = None,
    ) -> RunResult:
        """跑完一个任务。**永不无限循环**：任何路径都有终止原因。"""
        cfg = self.config
        # run_id 是一次运行的关联键：跨进程唯一的 uuid，外部传入可接上下游 trace。
        # 不要把 task_id 当 run_id —— 同一个 task 恢复/重跑会得到多个 run，混在一起就还原不出时间线。
        bus = bus or EventBus(run_id=f"{task_id}-{uuid.uuid4().hex[:8]}")
        started = time.perf_counter()
        deadline = started + cfg.max_seconds

        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(extra_messages)
        messages.append({"role": "user", "content": task})

        tools = self.registry.to_openai()
        ctx = ToolContext(
            task_id=task_id,
            granted_permissions=self.permissions,
            deadline_ms=int(deadline * 1e9),
        )

        steps = 0
        tool_calls_made = 0
        tokens = 0
        used_tool_calls: list[ToolCallResult] = []
        seen: Counter[str] = Counter()
        invalid_requests = 0

        bus.emit(
            "run_start",
            task_id=task_id,
            run_id=bus.run_id,
            max_steps=cfg.max_steps,
            max_seconds=cfg.max_seconds,
            tools=[s.name for s in self.registry.specs()],
        )

        def finish(reason: str, text: str = "", error: str | None = None) -> RunResult:
            elapsed_ms = (time.perf_counter() - started) * 1000
            bus.emit(
                "run_end",
                reason=reason,
                steps=steps,
                tool_calls=tool_calls_made,
                tokens=tokens,
                elapsed_ms=round(elapsed_ms, 1),
                error=error,
            )
            usage = self.llm.usage
            return RunResult(
                text=text,
                stop_reason=reason,
                steps=steps,
                tool_calls=tool_calls_made,
                tokens=tokens,
                elapsed_ms=elapsed_ms,
                messages=messages,
                tool_results=used_tool_calls,
                events=bus.events,
                usage={
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                    "cache_hit_tokens": usage.cache_hit_tokens,
                    "llm_calls": usage.calls,
                },
                error=error,
            )

        while True:
            # ---- 预算检查（循环条件，而不是靠 max_steps 一个变量）----
            if steps >= cfg.max_steps:
                return finish(StopReason.MAX_STEPS, error="超过最大步数")
            if time.perf_counter() >= deadline:
                return finish(StopReason.DEADLINE, error="超过总耗时预算")
            if tokens >= cfg.max_tokens:
                return finish(StopReason.BUDGET_TOKENS, error="超过 token 预算")
            if tool_calls_made >= cfg.max_tool_calls:
                return finish(StopReason.BUDGET_TOOLS, error="超过工具调用预算")

            steps += 1
            bus.emit("turn_start", turn=steps, messages=len(messages))

            # ---- 1. 调模型（带有限重试）----
            try:
                resp = await self._call_llm(messages, tools, steps, deadline, bus)
            except ConversationalError as exc:
                return finish(StopReason.LLM_FAILED, error=f"{exc.code}: {exc.message}")
            tokens += self.llm.usage.total_tokens  # 只增不减地同步总量

            bus.emit(
                "llm_response",
                turn=steps,
                finish_reason=resp.finish_reason,
                tool_calls=len(resp.tool_calls),
                text_chars=len(resp.text or ""),
                latency_ms=round(resp.latency_ms, 1),
                usage=resp.usage,
            )

            calls = _normalize_calls(resp)

            # ---- 2. 终止判断：必须先判「有没有工具调用」，再判文本 ----
            if not calls:
                if resp.truncated:
                    # 截断且无工具调用：重问也没用（max_tokens 一样），直接明确失败
                    return finish(StopReason.TRUNCATED, error="输出被 max_tokens 截断")
                text = (resp.text or "").strip()
                if text:
                    messages.append(_assistant_message(resp))
                    return finish(StopReason.COMPLETED, text=text)
                # 空回复：允许有限次重问
                if invalid_requests < cfg.empty_response_retries:
                    invalid_requests += 1
                    messages.append({"role": "user", "content": "请给出最终结论或调用工具继续排查。"})
                    continue
                return finish(StopReason.EMPTY_RESPONSE, error="模型既未给出文本也未调用工具")

            # ---- 3. 必须先落下 assistant(tool_calls) 消息 ----
            messages.append(_assistant_message(resp))

            # ---- 4. 预算：本批工具是否放得下（放不下就整批放弃，保持配对）----
            if tool_calls_made + len(calls) > cfg.max_tool_calls:
                for c in calls:
                    messages.append(
                        _tool_message(
                            c.id,
                            c.name,
                            _error_json("budget_exceeded", c.name, "工具调用预算耗尽，调用未执行"),
                        )
                    )
                return finish(StopReason.BUDGET_TOOLS, error="本批工具调用超出预算")

            # ---- 5. 去重护栏：同工具+同参数只执行一份 ----
            to_execute: list[ToolCall] = []
            for c in calls:
                key = f"{c.name}:{c.arguments_raw}"
                if seen[key] >= cfg.max_identical_calls:
                    invalid_requests += 1
                    messages.append(
                        _tool_message(
                            c.id,
                            c.name,
                            _error_json(
                                "duplicate_call",
                                c.name,
                                f"相同参数已执行 {seen[key]} 次，未重复执行；请更换参数或直接给结论。",
                            ),
                        )
                    )
                    continue
                seen[key] += 1
                to_execute.append(c)

            if not to_execute:
                messages.append({"role": "user", "content": "请基于已有观测直接给出结论。"})
                continue

            tool_calls_made += len(to_execute)
            for c in to_execute:
                bus.emit("tool_execution_start", turn=steps, call_id=c.id, tool=c.name)

            # ---- 6. 并行执行（保序），未知异常 → 终止而非伪造结果 ----
            bus.emit("tool_batch_start", turn=steps, count=len(to_execute))
            batch_started = time.perf_counter()
            try:
                results = await execute_many(
                    self.registry,
                    to_execute,
                    ctx=ctx,
                    max_concurrency=cfg.max_tool_concurrency,
                )
            except asyncio.CancelledError:
                # 取消（超时/上层 shutdown）必须原样传播，不能伪装成工具失败
                raise
            except Exception as exc:  # noqa: BLE001 - 未知异常必须是可见的终止
                bus.emit("tool_batch_end", turn=steps, crashed=repr(exc))
                for c in to_execute:
                    messages.append(
                        _tool_message(c.id, c.name, _error_json("tool_crash", c.name, repr(exc)))
                    )
                return finish(StopReason.TOOL_CRASH, error=f"工具未预期异常: {exc!r}")
            bus.emit(
                "tool_batch_end",
                turn=steps,
                ok=sum(1 for r in results if r.ok),
                failed=sum(1 for r in results if not r.ok),
                latency_ms=round((time.perf_counter() - batch_started) * 1000, 1),
            )

            # ---- 7. 每个调用都必须有一条 tool 消息（按 id 配对）----
            for call, res in zip(to_execute, results):
                used_tool_calls.append(res)
                messages.append(_tool_message(call.id, call.name, res.content))
                bus.emit(
                    "tool_execution_end",
                    turn=steps,
                    call_id=call.id,
                    tool=call.name,
                    ok=res.ok,
                    attempts=res.attempts,
                    error_code=res.error_code,
                    latency_ms=round(res.latency_ms, 1),
                    arguments=call.arguments_raw,
                )

    # -- LLM 调用：有限重试 + 完整事件 ---------------------------------------

    async def _call_llm(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        turn: int,
        deadline: float,
        bus: EventBus,
    ) -> LLMResponse:
        cfg = self.config
        last: ConversationalError | None = None
        for attempt in range(1, cfg.llm_max_attempts + 1):
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise LLMTimeoutError("总耗时预算已耗尽")
            bus.emit("llm_request", turn=turn, attempt=attempt, messages=len(messages), tools=len(tools))
            try:
                return await asyncio.wait_for(
                    self.llm.complete(
                        messages,
                        tools=tools or None,
                        max_tokens=cfg.max_completion_tokens,
                    ),
                    timeout=remaining,
                )
            except Exception as exc:  # noqa: BLE001
                # LLM 层错误已在 llm.py 里翻译过；这里只决定「要不要再试」
                err = exc if isinstance(exc, ConversationalError) else _translate(exc)
                last = err
                bus.emit(
                    "llm_error",
                    turn=turn,
                    attempt=attempt,
                    code=err.code,
                    retryable=err.retryable,
                    message=err.message,
                )
                if not err.retryable or attempt >= cfg.llm_max_attempts:
                    raise err from exc
                delay = self._backoff(attempt, err.wait_seconds)
                # 退避不能越过总预算：宁可早失败也不拖到超时
                if time.perf_counter() + delay >= deadline:
                    raise err from exc
                bus.emit("llm_retry", turn=turn, attempt=attempt, delay_ms=round(delay * 1000))
                await asyncio.sleep(delay)
        raise last or RuntimeError("unreachable")

    def _backoff(self, attempt: int, wait_seconds: float | None) -> float:
        """指数退避 + 抖动三选一：服务端给了 Retry-After 就听它的。"""
        cfg = self.config
        if wait_seconds is not None:
            return min(float(wait_seconds), cfg.llm_backoff_cap)
        base = min(cfg.llm_backoff_base * (2 ** (attempt - 1)), cfg.llm_backoff_cap)
        return base * (0.5 + random.random())  # full-ish jitter，防惊群


def _error_json(code: str, tool: str, message: str) -> str:
    return json.dumps({"ok": False, "error": {"code": code, "tool": tool, "message": message}}, ensure_ascii=False)


def _translate(exc: BaseException) -> ConversationalError:
    from .llm import translate_error

    return translate_error(exc)


__all__ = [
    "AgentConfig",
    "AgentLoop",
    "RunResult",
    "StopReason",
    "TERMINAL",
    "ToolTrace",
    "AgentBudgetExceeded",
]
