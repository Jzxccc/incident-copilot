"""演示：先看基础 RAG，再跑 Agent 循环。

    python demo.py            # 离线：用假模型回放，不联网、不花钱
    python demo.py --live     # 真调 DeepSeek（需要 .env 里的 DEEPSEEK_API_KEY）
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from agent import TOOL_DEFS, make_client, run_agent, search_docs  # noqa: E402

TASK = "checkout 接口变慢，错误率上升到 12%，帮我排查原因并给出处理建议。"

SYSTEM = """你是企业故障诊断助手。
先用工具获取事实，必要时用 search_docs 查内部文档；给出结论时要引用工具返回的具体字段和文档来源。
没有证据的部分明确写「未知」，不要编造。"""


# ---------------------------------------------------------------------------
# 假模型：按剧本回两条消息，用来离线演示整条循环
# ---------------------------------------------------------------------------


def fake_client():
    def tc(i, name, args):
        return SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))

    step1 = SimpleNamespace(
        content=None,
        tool_calls=[
            tc(1, "get_service_status", {"service": "checkout-api"}),
            tc(2, "get_recent_errors", {"service": "checkout-api"}),
            tc(3, "get_metric_summary", {"service": "checkout-api"}),
            tc(4, "get_metric_summary", {"service": "payment-api"}),
            tc(5, "search_docs", {"query": "postgres query timeout upstream timeout"}),
        ]
    )
    step2 = SimpleNamespace(
        tool_calls=None,
        content=(
            "**可能原因**：payment-api 的数据库连接池耗尽，拖慢 checkout-api。\n"
            "依据：checkout-api error_rate=0.12、日志 'upstream timeout contacting payment-api'；"
            "payment-api latency_p95_ms=980、日志 'postgres query timeout'。\n\n"
            "**处理建议**（来自 doc/payment-timeout.md）：扩容 payment-api 连接池、检查慢查询，"
            "并给 checkout-api 到 payment-api 的调用加超时与熔断。\n\n"
            "**未知信息**：没有数据库侧的实际连接数数据。"
        ),
    )
    script = [step1, step2]
    calls: list[dict] = []

    def dump(msg, exclude_none=True):
        """模拟 openai SDK 的 model_dump：真实对象会把 tool_calls 一起序列化。"""
        data = {"role": "assistant", "content": getattr(msg, "content", None)}
        if msg.tool_calls:
            data["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls
            ]
        return data

    async def create(**kwargs):
        calls.append(kwargs["messages"])
        msg = script[len(calls) - 1]
        msg.model_dump = lambda exclude_none=True: dump(msg)   # 绑到实例上，模拟 SDK 对象
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, calls


# ---------------------------------------------------------------------------
# RAG 单独演示
# ---------------------------------------------------------------------------


def demo_rag() -> None:
    print("=" * 70)
    print("第 4 步：基础 RAG —— search_docs('postgres query timeout')")
    print("=" * 70)
    for hit in search_docs("postgres query timeout", top_k=2):
        print(f"\n[{hit['source']}]\n{hit['text']}")


# ---------------------------------------------------------------------------
# Agent 循环演示
# ---------------------------------------------------------------------------


async def demo_agent(live: bool) -> None:
    print()
    print("=" * 70)
    print("第 1-3 步：Agent 循环（下面每行 [step N] 就是模型发起的一次工具调用）")
    print("=" * 70)

    if live:
        from dotenv import load_dotenv

        load_dotenv()
        if not os.environ.get("DEEPSEEK_API_KEY"):
            print("[warn] 没找到 DEEPSEEK_API_KEY，改用离线剧本")
            live = False

    if live:
        client = make_client()
        answer = await run_agent(client, TASK, system=SYSTEM)
    else:
        client, _ = fake_client()
        answer = await run_agent(client, TASK, system=SYSTEM)

    print()
    print("-" * 70)
    print("最终回答：")
    print(answer)


if __name__ == "__main__":
    try:  # Windows 控制台编码兜底，避免中文乱码
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    demo_rag()
    asyncio.run(demo_agent("--live" in sys.argv))
