"""工具注册表 + 安全执行器 —— Tool Calling 的「生产级」一半就在这里。

一个裸的 ``if name == "foo": foo(**args)`` 有 8 个坑，这里逐个堵：

1. 参数未校验         → 用 JSON Schema 校验（additionalProperties=False），校验信息回喂模型
2. 模型幻觉工具名      → ToolNotFoundError，并附「可用工具清单」回喂
3. 参数 JSON 解析失败  → 不抛栈，作为一次失败回喂
4. 无超时             → asyncio.timeout 截断（注意：超时 ≠ 可重试，见 notes 2.2）
5. 权限越界           → ToolPermissionError，绝不下发到真实实现
6. 执行崩溃           → 可预期错误 → 可回喂；**未知异常直接上抛**，不要 except Exception 吞掉
7. 结果过大           → 截断后再进上下文，防上下文被单个工具撑爆
8. 并发失控           → 并行 tool calls 有并发上限；同键工具**强制串行**（顺序是契约）

返回值统一为 :class:`ToolCallResult`，``ok=False`` 时 ``content`` 就是给模型看的结构化错误，
这正是 Tool Calling 相对「解析字符串再重试」的核心优势：错误也是消息。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from ..agent.errors import (
    ConversationalError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolTimeoutError,
    ToolValidationError,
)
from ..agent.llm import ToolCall

# ---------------------------------------------------------------------------
# 定义
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    permission: str = "diagnostics:read"
    read_only: bool = True
    timeout_ms: int = 3000
    retryable: bool = False
    max_retries: int = 0
    result_max_chars: int = 4000
    serialize_key: str | None = None   # 共享该键的工具调用强制串行

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(slots=True)
class ToolContext:
    """一次工具调用的执行上下文 —— 权限、任务、调用方都要从上下文拿，不能只靠参数。"""

    task_id: str = ""
    granted_permissions: frozenset[str] = field(default_factory=frozenset)
    deadline_ms: float | None = None
    attempt: int = 1


Handler = Callable[..., Awaitable[Any]]


@dataclass(slots=True)
class RegisteredTool:
    spec: ToolSpec
    handler: Handler
    validator: Draft202012Validator


@dataclass(slots=True)
class ToolCallResult:
    call_id: str
    name: str
    ok: bool
    content: str
    latency_ms: float
    attempts: int = 1
    error_code: str | None = None
    error: str | None = None
    retryable: bool = False   # 失败是否可重试（供 loop 决定是否值得把错误回喂模型）


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    # -- 注册 ---------------------------------------------------------------

    def tool(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        permission: str = "diagnostics:read",
        read_only: bool = True,
        timeout_ms: int = 3000,
        retryable: bool = False,
        max_retries: int = 0,
        result_max_chars: int = 4000,
        serialize_key: str | None = None,
    ) -> Callable[[Handler], Handler]:
        try:
            validator = Draft202012Validator(parameters)
        except SchemaError as exc:  # pragma: no cover - 注册期就该炸
            raise ValueError(f"工具 {name} 的 parameters 不是合法 JSON Schema: {exc}") from exc

        def decorator(fn: Handler) -> Handler:
            if name in self._tools:
                raise ValueError(f"工具重复注册: {name}")
            if not inspect.iscoroutinefunction(fn):
                raise TypeError(f"工具 {name} 必须是 async 函数（否则超时/并发都管不住）")
            spec = ToolSpec(
                name=name,
                description=description,
                parameters=parameters,
                permission=permission,
                read_only=read_only,
                timeout_ms=timeout_ms,
                retryable=retryable,
                max_retries=max_retries,
                result_max_chars=result_max_chars,
                serialize_key=serialize_key,
            )
            self._tools[name] = RegisteredTool(spec=spec, handler=fn, validator=validator)
            return fn

        return decorator

    # -- 查询 ---------------------------------------------------------------

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def to_openai(self) -> list[dict[str, Any]]:
        return [t.spec.to_openai() for t in self._tools.values()]


# ---------------------------------------------------------------------------
# 单次执行
# ---------------------------------------------------------------------------


def dumps_tool_result(payload: Any) -> str:
    """工具结果是**字符串**进消息：模型看得懂、也能被截断；不要塞 Python repr。"""
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, default=str)


def error_content(code: str, name: str, message: str, *, available: Sequence[str] | None = None) -> str:
    payload: dict[str, Any] = {"ok": False, "error": {"code": code, "tool": name, "message": message}}
    if available:
        payload["error"]["available_tools"] = list(available)
    return json.dumps(payload, ensure_ascii=False)


async def execute_one(
    registry: ToolRegistry,
    call: ToolCall,
    *,
    ctx: ToolContext,
    semaphore: asyncio.Semaphore | None = None,
    locks: dict[str, asyncio.Lock] | None = None,
    max_retries: int | None = None,
) -> ToolCallResult:
    started = time.perf_counter()

    def elapsed() -> float:
        return (time.perf_counter() - started) * 1000

    # 1) 工具存在？
    tool = registry.get(call.name)
    if tool is None:
        return ToolCallResult(
            call_id=call.id,
            name=call.name,
            ok=False,
            content=error_content(
                "tool_not_found", call.name, f"没有名为 {call.name} 的工具", available=registry.names()
            ),
            latency_ms=elapsed(),
            error_code=ToolNotFoundError.code,
            error="tool_not_found",
        )

    spec = tool.spec

    # 2) 权限 —— 在解析参数之前拦，越权请求连参数都不该被处理
    if spec.permission not in ctx.granted_permissions:
        return ToolCallResult(
            call_id=call.id,
            name=call.name,
            ok=False,
            content=error_content(
                "tool_permission", call.name, f"缺少权限 {spec.permission}，拒绝执行"
            ),
            latency_ms=elapsed(),
            error_code=ToolPermissionError.code,
            error=f"missing permission {spec.permission}",
        )

    # 3) 解析参数 JSON
    args: dict[str, Any]
    if call.arguments_error:
        return _validation_failure(call, spec, call.arguments_error, elapsed())
    raw = (call.arguments_raw or "").strip()
    if raw == "":
        args = {}
    else:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return _validation_failure(call, spec, f"arguments 不是合法 JSON: {exc.msg}", elapsed())
        if not isinstance(parsed, dict):
            return _validation_failure(call, spec, "arguments 必须是 JSON 对象", elapsed())
        args = parsed

    # 4) 参数校验（JSON Schema）
    errors = sorted(tool.validator.iter_errors(args), key=lambda e: list(e.absolute_path))
    if errors:
        detail = "; ".join(
            f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}" for e in errors[:5]
        )
        return _validation_failure(call, spec, f"参数校验失败: {detail}", elapsed())

    # 5) 执行（并发上限 + 同键串行 + 超时 + 有限重试）
    attempt_limit = 1 + (spec.max_retries if max_retries is None else max_retries)
    attempts = 0
    lock = None
    if spec.serialize_key:
        key = spec.serialize_key.format(**args) if "{" in spec.serialize_key else spec.serialize_key
        locks = locks if locks is not None else {}
        lock = locks.setdefault(key, asyncio.Lock())

    while True:
        attempts += 1
        try:
            timeout_s = spec.timeout_ms / 1000
            if ctx.deadline_ms is not None:
                # 工具超时不能超出本次运行剩余预算（纳秒级 deadline 由 loop 传入）
                remaining = ctx.deadline_ms / 1e9 - time.perf_counter()
                timeout_s = min(timeout_s, max(remaining, 0.001))
            if lock is not None:
                async with lock:
                    payload = await asyncio.wait_for(
                        tool.handler(ctx, **args), timeout=timeout_s
                    )
            else:
                payload = await asyncio.wait_for(tool.handler(ctx, **args), timeout=timeout_s)
            break
        except (TimeoutError, asyncio.TimeoutError):
            # 超时 = 不知道外部发生了什么。只读工具这里**不重试**（注：全只读是特性，不是通例）
            message = f"工具 {spec.name} 超时 {spec.timeout_ms}ms"
            return ToolCallResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                content=error_content("tool_timeout", spec.name, message),
                latency_ms=elapsed(),
                attempts=attempts,
                error_code=ToolTimeoutError.code,
                error=message,
            )
        except ConversationalError as exc:
            can_retry = (
                exc.retryable
                and attempts < attempt_limit
                and spec.read_only          # 有副作用的工具没有幂等键就绝不重试
            )
            if can_retry:
                await asyncio.sleep(min(0.2 * (2 ** (attempts - 1)), 2.0))
                continue
            message = exc.message or str(exc)
            return ToolCallResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                content=error_content(exc.code, spec.name, message),
                latency_ms=elapsed(),
                attempts=attempts,
                error_code=exc.code,
                error=message,
            )
        # 未知异常（bug）不在这里捕获 —— 交给 loop 层决定是否终止整次运行

    # 结果过大 → 截断，防止单个工具把上下文撑爆（上下文工程的最小一步）
    body = dumps_tool_result(payload)
    truncated = bool(spec.result_max_chars) and len(body) > spec.result_max_chars
    if truncated:
        preview = body[: spec.result_max_chars]
        content = json.dumps(
            {"ok": True, "truncated": True, "original_chars": len(body), "preview": preview},
            ensure_ascii=False,
        )
    else:
        content = json.dumps({"ok": True, "data": payload}, ensure_ascii=False, default=str)

    return ToolCallResult(
        call_id=call.id,
        name=call.name,
        ok=True,
        content=content,
        latency_ms=elapsed(),
        attempts=attempts,
    )


def _validation_failure(
    call: ToolCall, spec: ToolSpec, message: str, elapsed_ms: float
) -> ToolCallResult:
    return ToolCallResult(
        call_id=call.id,
        name=spec.name,
        ok=False,
        content=error_content(ToolValidationError.code, spec.name, message),
        latency_ms=elapsed_ms,
        error_code=ToolValidationError.code,
        error=message,
    )


# ---------------------------------------------------------------------------
# 并行执行一批 tool calls
# ---------------------------------------------------------------------------


async def execute_many(
    registry: ToolRegistry,
    calls: Sequence[ToolCall],
    *,
    ctx: ToolContext,
    max_concurrency: int = 4,
    max_retries: int | None = None,
) -> list[ToolCallResult]:
    """并行执行，但**结果顺序与 calls 顺序一一对应**。

    为什么必须保序：助手消息的 tool_calls 顺序 + 随后 tool 消息的顺序，
    虽然协议上靠 tool_call_id 配对，但保序能让 trace、测试和模型都更好读。
    """
    if not calls:
        return []
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    locks: dict[str, asyncio.Lock] = {}

    async def run(call: ToolCall) -> ToolCallResult:
        async with semaphore:
            return await execute_one(
                registry, call, ctx=ctx, locks=locks, max_retries=max_retries
            )

    results = await asyncio.gather(*(run(c) for c in calls), return_exceptions=True)
    out: list[ToolCallResult] = []
    for call, res in zip(calls, results):
        if isinstance(res, BaseException):
            raise res  # 未知异常穿透：让上层明确失败，而不是伪造一条「工具失败」
        out.append(res)
    return out


registry = ToolRegistry()
