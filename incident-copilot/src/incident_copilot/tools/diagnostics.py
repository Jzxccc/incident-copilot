"""只读诊断工具集（第一版**禁止任何写操作**）。

每个工具都是 `@registry.tool(...)` 注册的纯只读函数，失败语义显式：
    - 参数非法          → ToolValidationError（回喂模型重生成参数）
    - 服务/日志不存在    → ToolExecutionError(not_found)
    - 注入型故障        → ToolTimeoutError / ToolExecutionError(retryable)
这些故障注入钩子专为「故障注入测试」（计划 D9）准备。
"""

from __future__ import annotations

import asyncio
from typing import Any

from ..agent.errors import ToolExecutionError, ToolTimeoutError
from .registry import ToolContext, ToolSpec, registry

# ---------------------------------------------------------------------------
# 模拟数据
# ---------------------------------------------------------------------------

SERVICES: dict[str, dict[str, Any]] = {
    "checkout-api": {"status": "degraded", "replicas": 6, "healthy": 4, "version": "v2.14.3"},
    "payment-api": {"status": "healthy", "replicas": 4, "healthy": 4, "version": "v3.1.0"},
    "user-service": {"status": "degraded", "replicas": 2, "healthy": 2, "version": "v1.9.0"},
    "order-worker": {"status": "unhealthy", "replicas": 3, "healthy": 0, "version": "v0.8.1"},
}

ERROR_LOGS: dict[str, list[dict[str, Any]]] = {
    "checkout-api": [
        {"ts": "2026-12-02T10:01:12Z", "level": "ERROR", "msg": "upstream timeout contacting payment-api", "trace": "checkout->payment"},
        {"ts": "2026-12-02T10:02:44Z", "level": "ERROR", "msg": "connection pool exhausted (wait=2500ms)", "trace": "checkout->payment"},
        {"ts": "2026-12-02T10:03:05Z", "level": "WARN", "msg": "retry budget exhausted for payment-api", "trace": "checkout->payment"},
        {"ts": "2026-12-02T10:05:31Z", "level": "ERROR", "msg": "HTTP 504 from payment-api (p99=3.2s)", "trace": "checkout->payment"},
    ],
    "payment-api": [
        {"ts": "2026-12-02T10:01:10Z", "level": "ERROR", "msg": "db connection pool exhausted", "trace": "payment->postgres"},
        {"ts": "2026-12-02T10:02:40Z", "level": "ERROR", "msg": "postgres query timeout after 3000ms", "trace": "payment->postgres"},
    ],
    "user-service": [
        {"ts": "2026-12-02T09:58:00Z", "level": "WARN", "msg": "gc pause 800ms", "trace": "user-service"},
    ],
    "order-worker": [
        {"ts": "2026-12-02T09:55:00Z", "level": "ERROR", "msg": "queue partition leadership lost", "trace": "order-worker->kafka"},
        {"ts": "2026-12-02T09:56:00Z", "level": "ERROR", "msg": "kafka consumer group rebalance loop", "trace": "order-worker->kafka"},
    ],
}

METRICS: dict[str, dict[str, dict[str, float]]] = {
    "checkout-api": {
        "latency_p95_ms": {"value": 1180.0, "baseline": 220.0},
        "error_rate": {"value": 0.12, "baseline": 0.005},
        "qps": {"value": 820.0, "baseline": 810.0},
    },
    "payment-api": {
        "latency_p95_ms": {"value": 980.0, "baseline": 180.0},
        "error_rate": {"value": 0.04, "baseline": 0.002},
        "db_pool_wait_ms": {"value": 2100.0, "baseline": 30.0},
    },
    "user-service": {
        "latency_p95_ms": {"value": 260.0, "baseline": 200.0},
        "error_rate": {"value": 0.008, "baseline": 0.005},
    },
    "order-worker": {
        "queue_lag": {"value": 42000.0, "baseline": 100.0},
        "consumer_rebalance_per_min": {"value": 18.0, "baseline": 0.1},
    },
}


# ---------------------------------------------------------------------------
# 故障注入（测试用：world.faults["get_service_status"] = Fault(...)）
# ---------------------------------------------------------------------------

class Fault:
    """在某个工具上注入一次或多次故障。"""

    def __init__(self, kind: str, *, times: int = 1, delay: float = 0.0, message: str = "") -> None:
        self.kind = kind          # "timeout" | "retryable" | "crash"
        self.times = times
        self.delay = delay
        self.message = message


class World:
    """可被测试修改的模拟世界（含故障注入）。"""

    def __init__(self) -> None:
        self.services = {k: dict(v) for k, v in SERVICES.items()}
        self.error_logs = {k: list(v) for k, v in ERROR_LOGS.items()}
        self.metrics = {k: {m: dict(v) for m, v in mv.items()} for k, mv in METRICS.items()}
        self.faults: dict[str, Fault] = {}
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    async def trip(self, name: str, args: dict[str, Any], ctx: ToolContext) -> None:
        """在工具真实逻辑之前检查故障。"""
        self.calls.append((name, dict(args), {"task_id": ctx.task_id, "deadline_ms": ctx.deadline_ms}))
        fault = self.faults.get(name)
        if fault is None or fault.times <= 0:
            return
        fault.times -= 1
        if fault.delay:
            await asyncio.sleep(fault.delay)
        if fault.kind == "timeout":
            await asyncio.sleep(10)           # 交给外层 asyncio.timeout 截断
        elif fault.kind == "retryable":
            if fault.message:
                raise ToolExecutionError(fault.message, status_code=503)
            err = ToolExecutionError("上游 503（可重试）", status_code=503)
            err.retryable = True              # 工具自己声明：这次失败可以重试
            raise err
        elif fault.kind == "crash":
            raise RuntimeError("注入的未知崩溃：应为非预期错误，不应被吞掉")


world = World()


# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------


SERVICE_ENUM = sorted(SERVICES)


@registry.tool(
    name="get_service_status",
    description="查询某个服务的运行状态：副本数、健康副本数、当前版本。",
    parameters={
        "type": "object",
        "properties": {
            "service": {"type": "string", "enum": SERVICE_ENUM, "description": "服务名"},
        },
        "required": ["service"],
        "additionalProperties": False,
    },
    permission="diagnostics:read",
    read_only=True,
    timeout_ms=3000,
)
async def get_service_status(ctx: ToolContext, service: str) -> dict[str, Any]:
    await world.trip("get_service_status", {"service": service}, ctx)
    data = world.services.get(service)
    if data is None:
        raise ToolExecutionError(f"服务不存在: {service}", status_code=404)
    return {"service": service, **data}


@registry.tool(
    name="get_recent_errors",
    description="查询某个服务最近的错误日志（按时间倒序）。",
    parameters={
        "type": "object",
        "properties": {
            "service": {"type": "string", "enum": SERVICE_ENUM},
            "window_minutes": {"type": "integer", "minimum": 1, "maximum": 1440, "default": 30},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
        },
        "required": ["service"],
        "additionalProperties": False,
    },
    permission="diagnostics:read",
    read_only=True,
    timeout_ms=3000,
)
async def get_recent_errors(
    ctx: ToolContext, service: str, window_minutes: int = 30, limit: int = 10
) -> dict[str, Any]:
    await world.trip(
        "get_recent_errors",
        {"service": service, "window_minutes": window_minutes, "limit": limit},
        ctx,
    )
    if service not in world.error_logs:
        raise ToolExecutionError(f"服务不存在: {service}", status_code=404)
    logs = world.error_logs[service][:limit]
    return {"service": service, "window_minutes": window_minutes, "count": len(logs), "logs": logs}


@registry.tool(
    name="get_metric_summary",
    description="查询某个服务的核心指标摘要，并给出与基线的偏离。",
    parameters={
        "type": "object",
        "properties": {
            "service": {"type": "string", "enum": SERVICE_ENUM},
            "metrics": {
                "type": "array",
                "items": {"type": "string"},
                "description": "指标名列表；省略则返回全部",
            },
        },
        "required": ["service"],
        "additionalProperties": False,
    },
    permission="diagnostics:read",
    read_only=True,
    timeout_ms=3000,
)
async def get_metric_summary(
    ctx: ToolContext, service: str, metrics: list[str] | None = None
) -> dict[str, Any]:
    await world.trip("get_metric_summary", {"service": service, "metrics": metrics}, ctx)
    if service not in world.metrics:
        # 服务存在但只有部分指标（例如 payment-api 没有 qps）是正常情况，不要当错误
        raise ToolExecutionError(f"服务不存在: {service}", status_code=404)
    data = world.metrics[service]
    requested = list(metrics or [])
    found = {m: data[m] for m in requested if m in data}
    missing = [m for m in requested if m not in data]
    if not requested:
        found = dict(data)
    if not found and requested:
        raise ToolExecutionError(
            f"指标不存在: {', '.join(missing)}；该服务可用指标: {', '.join(data)}", status_code=404
        )
    summary = {
        name: {
            "value": v["value"],
            "baseline": v["baseline"],
            "ratio": round(v["value"] / v["baseline"], 2) if v["baseline"] else None,
        }
        for name, v in found.items()
    }
    payload: dict[str, Any] = {"service": service, "metrics": summary}
    if missing:
        payload["missing_metrics"] = missing
        payload["available_metrics"] = sorted(data)
    return payload


def tool_specs() -> list[ToolSpec]:
    """导出给 LLM 的工具定义（schema 由参数 schema 自动生成）。"""
    return registry.specs()
