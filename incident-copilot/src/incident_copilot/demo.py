"""演示入口：跑一次真实的 DeepSeek Agent 循环，打印事件时间线。

用法（在 incident-copilot 目录下）：
    .\\.venv\\Scripts\\python.exe -m incident_copilot.demo "checkout 接口变慢，帮我排查"
    .\\.venv\\Scripts\\python.exe -m incident_copilot.demo --offline

``--offline`` 用 ScriptedLLM 回放一段「并行调用 3 个工具 → 给结论」的固定剧本，
不需要 API key，也能看到完整的消息配对、事件时间线与预算统计。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from dotenv import load_dotenv

from .agent.events import EventBus
from .agent.llm import DeepSeekClient, DeepSeekConfig, LLMResponse, ScriptedLLM, ToolCall
from .agent.loop import AgentConfig, AgentLoop, RunResult
from .tools.diagnostics import tool_specs  # noqa: F401  (import 即注册)
from .tools.registry import registry


def _system_prompt() -> str:
    from pathlib import Path

    path = Path(__file__).parent / "prompts" / "diagnosis.md"
    return path.read_text(encoding="utf-8")


def offline_llm() -> ScriptedLLM:
    """一段固定剧本：第 1 轮并行查 3 个服务，第 2 轮给结论。"""

    def call(cid: str, name: str, args: dict) -> ToolCall:
        return ToolCall(id=cid, name=name, arguments_raw=json.dumps(args, ensure_ascii=False))

    return ScriptedLLM(
        scripts=[
            LLMResponse(
                text=None,
                tool_calls=[
                    call("c1", "get_service_status", {"service": "checkout-api"}),
                    call("c2", "get_recent_errors", {"service": "checkout-api", "limit": 5}),
                    call("c3", "get_metric_summary", {"service": "checkout-api"}),
                    # 故意带一个幻觉工具名和一次非法参数：演示错误回喂
                    call("c4", "get_deploy_history", {"service": "checkout-api"}),
                    call("c5", "get_metric_summary", {"service": "checkout-api", "metrics": ["db_pool_wait_ms"]}),
                ],
                finish_reason="tool_calls",
                usage={"prompt_tokens": 900, "completion_tokens": 120, "total_tokens": 1020},
            ),
            LLMResponse(
                text=(
                    "**可能原因**\n"
                    "1. checkout-api 依赖 payment-api，而 payment-api 的 postgres 连接池耗尽导致其延迟升高，"
                    "checkout-api 的 HTTP 连接池随之耗尽并返回 504。（依据：checkout-api error_rate=0.12 / "
                    "logs 中 'upstream timeout contacting payment-api'；payment-api db_pool_wait_ms=2100ms）\n\n"
                    "**未知信息**\n"
                    "- 没有支付网关侧的错误率数据，无法确认是否影响下游支付成功率。\n\n"
                    "**排查建议**\n"
                    "1. 立即扩容 payment-api 的数据库连接池并检查慢查询。\n"
                    "2. 为 checkout-api 到 payment-api 的调用设置更短的超时与熔断。"
                ),
                tool_calls=[],
                finish_reason="stop",
                usage={"prompt_tokens": 2100, "completion_tokens": 260, "total_tokens": 2360},
            ),
        ]
    )


def _setup_stdio() -> None:
    """Windows 控制台 / 被管道重定向时，保证中文和符号不炸、不乱码。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover
            pass


def render(result: RunResult, bus: EventBus) -> None:
    print("=" * 78)
    print("事件时间线")
    print("=" * 78)
    for e in bus.events:
        d = e.to_dict()
        turn = f"turn={d['turn']} " if "turn" in d else ""
        print(f"[{d['seq']:>3}] {d['type']:<22} {turn}{json.dumps(d.get('data', {}), ensure_ascii=False)}")

    print()
    print("=" * 78)
    print("最终消息序列（这是下一轮请求真正会发出去的东西）")
    print("=" * 78)
    for m in result.messages:
        role = m["role"]
        if role == "assistant" and m.get("tool_calls"):
            calls = ", ".join(f"{tc['function']['name']}#{tc['id']}" for tc in m["tool_calls"])
            print(f"[assistant] -> 请求工具: {calls}")
        elif role == "tool":
            print(f"[tool   {m['tool_call_id']}] {m['content'][:220]}")
        else:
            text = (m.get("content") or "").replace("\n", " ")
            print(f"[{role:<9}] {text[:220]}")

    print()
    print("=" * 78)
    print("运行结果")
    print("=" * 78)
    print(result.summary())
    print(f"usage: {json.dumps(result.usage, ensure_ascii=False)}")
    if result.error:
        print(f"error: {result.error}")
    print()
    print(result.text or "(无最终文本)")


async def _main(args: argparse.Namespace) -> int:
    if args.offline:
        llm = offline_llm()
    else:
        load_dotenv()
        try:
            llm = DeepSeekClient(DeepSeekConfig.from_env())
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 无法初始化真实客户端：{exc}")
            print("[warn] 改用 --offline 剧本回放，仅演示链路。\n")
            llm = offline_llm()

    agent = AgentLoop(
        llm,
        registry,
        AgentConfig(max_steps=args.max_steps, max_seconds=args.max_seconds),
        system_prompt=_system_prompt(),
    )
    bus = EventBus()
    result = await agent.run(args.task, bus=bus)
    render(result, bus)
    await llm.aclose()
    return 0 if result.completed else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Incident Copilot 基础 Agent 循环演示")
    parser.add_argument(
        "task",
        nargs="?",
        default="checkout 接口变慢，监控显示错误率上升，帮我排查原因。",
        help="故障描述",
    )
    parser.add_argument("--offline", action="store_true", help="不发网络请求，用剧本回放")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    args = parser.parse_args(argv)
    _setup_stdio()
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
