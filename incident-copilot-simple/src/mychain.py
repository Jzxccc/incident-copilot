"""真实链路练习：从零写一遍 model -> tool calling -> loop。

规则：
  1. 不要打开 agent.py（卡住超过 10 分钟才允许看其中一个函数）
  2. 允许看 OpenAI 文档、你自己写的笔记
  3. 写完运行：../.venv/Scripts/python.exe mychain.py

验收标准（全部满足才算过）：
  [ ] 运行后能打印每一步的工具调用（工具名 + 参数）
  [ ] 最终回答里引用了工具返回的具体字段（不是空话）
  [ ] 工具收到不存在的 service 时不崩，错误以 JSON 形式回到模型，模型能自己纠正
  [ ] 把 max_steps 改成 1，程序返回明确的失败文本，不抛异常
  [ ] 整个过程中没有出现 400
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from openai import AsyncOpenAI

MODEL = "deepseek-chat"

# 数据给你，别花时间编
SERVICES = {
    "checkout-api": {"status": "degraded", "replicas": 6, "healthy": 4},
    "payment-api": {"status": "healthy", "replicas": 4, "healthy": 4},
    "order-worker": {"status": "unhealthy", "replicas": 3, "healthy": 0},
}
METRICS = {
    "checkout-api": {"latency_p95_ms": 1180, "error_rate": 0.12},
    "payment-api": {"latency_p95_ms": 980, "error_rate": 0.04},
    "order-worker": {"queue_lag": 42000, "error_rate": 0.01},
}


def make_client() -> AsyncOpenAI:
    """返回指向 DeepSeek 的 AsyncOpenAI。api_key 从 DEEPSEEK_API_KEY 读。

    提示：base_url 默认 https://api.deepseek.com；timeout 记得设。
    """
    raise AsyncOpenAI(
        api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=60s,
    )


# TODO: 两个工具定义（get_service_status / get_metric_summary）
# 要求：service 参数用 enum 约束到 SERVICES 的键；两个都要有 description
TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "获取服务状态",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {
                        "type": "string",
                        "enum": list(SERVICES),
                    }
                },
                "required": ["service"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_metric_summary",
            "description": "查询服务核心指标",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {
                        "type": "string",
                        "enum": list(SERVICES),
                    }
                },
                "required": ["service"]
            }
        }
    }
]


def run_tool(name: str, args: dict) -> str:
    """执行工具，返回字符串（会作为 tool 消息的 content）。

    契约：任何错误都不许抛异常，转成 {"ok": false, "error": "..."} 返回。
    """
    raise NotImplementedError("写我")


async def run_agent(client: AsyncOpenAI, task: str, max_steps: int = 6) -> str:
    """循环直到模型不再调工具。

    契约：
      1) 发 messages + TOOLS 给模型
      2) 没有 tool_calls -> 返回 message.content
      3) 有 tool_calls -> 把 assistant 消息存进去，执行每个调用，把结果 append 成 tool 消息，回到 1)
      4) 步数用完 -> 返回一段明确的失败文本（包含 max_steps 的值）
    """
    raise NotImplementedError("写我")


SYSTEM = """你是企业故障诊断助手。
先用工具获取事实；给出结论时必须引用工具返回的具体字段和数值。
没有证据的部分明确写「未知」，不要编造。"""

TASK = "checkout 接口变慢，错误率上升到 12%，帮我排查原因并给出处理建议。"


async def main() -> None:
    client = make_client()
    answer = await run_agent(client, TASK)
    print("\n" + "=" * 60 + "\n最终回答：\n" + answer)


if __name__ == "__main__":
    asyncio.run(main())
