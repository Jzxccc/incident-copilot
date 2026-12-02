"""Incident Copilot · 简单版

整个项目就这一个文件，四样东西：
    1. 基础模型调用   -> ask()
    2. Tool Calling   -> run_tool() + TOOL_DEFS
    3. Agent 循环      -> run_agent()
    4. 基础 RAG        -> search_docs()

跑起来：python demo.py（默认离线，不花钱）
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

from openai import AsyncOpenAI

# ===========================================================================
# 1. 基础模型调用
# ===========================================================================


def make_client() -> AsyncOpenAI:
    """DeepSeek 用 OpenAI 兼容接口，换个 base_url 就行。"""
    return AsyncOpenAI(
        api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=60,
    )


async def ask(client, messages: list[dict], tools: list[dict] | None = None):
    """一次模型调用。只做一件事：把消息发出去，把回复拿回来。"""
    resp = await client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        tools=tools or None,
        temperature=0,
        max_tokens=1024,
    )
    return resp.choices[0]


# ===========================================================================
# 2. Tool Calling
# ===========================================================================

# ---- 模拟的只读数据（第一版不准有写操作）----
SERVICES = {
    "checkout-api": {"status": "degraded", "replicas": 6, "healthy": 4},
    "payment-api": {"status": "healthy", "replicas": 4, "healthy": 4},
    "order-worker": {"status": "unhealthy", "replicas": 3, "healthy": 0},
}
ERRORS = {
    "checkout-api": ["upstream timeout contacting payment-api", "connection pool exhausted"],
    "payment-api": ["db connection pool exhausted", "postgres query timeout after 3000ms"],
    "order-worker": ["kafka consumer group rebalance loop"],
}
METRICS = {
    "checkout-api": {"latency_p95_ms": 1180, "error_rate": 0.12},
    "payment-api": {"latency_p95_ms": 980, "error_rate": 0.04},
    "order-worker": {"queue_lag": 42000, "error_rate": 0.01},
}

# ---- 运维文档（RAG 用）----
DOCS = {
    "doc/payment-timeout.md": (
        "payment-api 报 postgres query timeout 时，先查数据库连接池。"
        "连接池耗尽会让 latency_p95_ms 升高，并让调用方 checkout-api 出现 upstream timeout 和 502/504。"
        "处理方式：扩容连接池、检查慢查询，同时对 checkout-api 到 payment-api 的调用加超时与熔断。"
    ),
    "doc/checkout-slow.md": (
        "checkout-api 变慢通常有两个原因：一是自身 CPU 打满，二是下游依赖变慢。"
        "先看 error_rate 与 latency_p95_ms 是否同时升高，再检查依赖服务的健康副本数。"
    ),
    "doc/kafka-rebalance.md": (
        "order-worker 报 rebalance loop 说明消费组不稳定，常见原因是单次处理超过 max.poll.interval.ms，"
        "或处理超时导致被踢出消费组。先看 queue_lag 是否持续增长。"
    ),
}

# ---- 工具定义：告诉模型有哪些工具 ----
TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "查询服务状态：副本数、健康副本数",
            "parameters": {
                "type": "object",
                "properties": {"service": {"type": "string", "enum": list(SERVICES)}},
                "required": ["service"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recent_errors",
            "description": "查询服务最近的错误日志",
            "parameters": {
                "type": "object",
                "properties": {"service": {"type": "string", "enum": list(SERVICES)}},
                "required": ["service"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_metric_summary",
            "description": "查询服务核心指标",
            "parameters": {
                "type": "object",
                "properties": {"service": {"type": "string", "enum": list(SERVICES)}},
                "required": ["service"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "检索内部运维文档（RAG）",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
]


def run_tool(name: str, args: dict) -> str:
    """执行工具。返回**字符串**——它会作为 tool 消息的内容发给模型。

    错误也不抛异常，而是变成一段 JSON 回给模型，让它自己改参数重试。这叫"错误也是消息"。
    """
    try:
        service = args.get("service")
        if name in ("get_service_status", "get_recent_errors", "get_metric_summary"):
            if service not in SERVICES:
                raise ValueError(f"未知服务 {service!r}，可用：{list(SERVICES)}")

        if name == "get_service_status":
            return _json(SERVICES[service])
        if name == "get_recent_errors":
            return _json({"service": service, "errors": ERRORS[service]})
        if name == "get_metric_summary":
            return _json({"service": service, "metrics": METRICS[service]})
        if name == "search_docs":
            return _json(search_docs(args.get("query", ""), int(args.get("top_k", 2))))
        raise ValueError(f"没有这个工具：{name!r}")
    except Exception as e:  # 参数错、工具不存在，都回喂给模型，而不是让程序崩
        return _json({"ok": False, "error": str(e)})


# ===========================================================================
# 3. Agent 循环
# ===========================================================================


async def run_agent(client, task: str, max_steps: int = 6, system: str = "") -> str:
    """核心就这三步，循环到模型不再调工具为止：

        发消息 -> 有 tool_calls 就执行并把结果塞回消息 -> 再发消息
    """
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": task})

    for step in range(1, max_steps + 1):
        choice = await ask(client, messages, TOOL_DEFS)
        msg = choice.message

        # ① 没有工具调用 = 模型给出了最终答案，结束
        if not msg.tool_calls:
            return msg.content or ""

        # ② 先把助手这条消息原样存下来（后面 tool 消息要靠它的 id 配对，少了一条就 400）
        messages.append(msg.model_dump(exclude_none=True))

        # ③ 执行每个工具，把结果作为 tool 消息追加
        for tc in msg.tool_calls:
            args = _parse_args(tc.function.arguments)
            print(f"  [step {step}] {tc.function.name}({args})")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": run_tool(tc.function.name, args),
                }
            )

    # ④ 步数用完还没结论：明确失败，不要无限转
    return f"（超过最大步数 {max_steps}，未能给出结论）"


def _parse_args(raw: str) -> dict:
    """模型给的参数是 JSON 字符串，可能不合法。解析失败就当空参数，让工具报错回喂。"""
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


# ===========================================================================
# 4. 基础 RAG（不依赖向量库：关键词重叠打分）
# ===========================================================================


def search_docs(query: str, top_k: int = 2) -> list[dict]:
    """最朴素的检索：按关键词重叠数打分，取前 top_k 段，带回来源文件名。

    换成向量检索（embedding + 余弦相似度）时，只需要替换这一个函数。
    """
    words = set(re.findall(r"[a-zA-Z_]+", query.lower()))
    scored = []
    for path, text in DOCS.items():
        score = sum(1 for w in words if w in text.lower())
        if score:
            scored.append((score, path, text))
    scored.sort(reverse=True)
    return [{"source": path, "text": text} for _, path, text in scored[:top_k]]


# ===========================================================================
# 小工具
# ===========================================================================


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)
