"""基础模型调用层（DeepSeek，OpenAI 兼容接口）。

这一层只负责「把一次对话请求变成一次可观测、可分类、可计量的回答」，
不负责工具、不负责循环 —— 那是 registry.py 和 loop.py 的事。

四个容易漏的点，都在这里处理：
1. **超时**：httpx timeout 分连接/读，给「整体预算」而不是只给 read timeout。
2. **错误翻译**：openai SDK 的 5 类异常 → 本项目语义异常（errors.py）。
3. **截断**：``finish_reason == "length"`` 时不能重试（重试同样会超长），要上抛给调用方扩预算。
4. **用量**：token 计数要跨轮累加，作为预算和成本的依据。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx
import openai
from openai import AsyncOpenAI

from .errors import (
    ConversationalError,
    LLMAuthError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMRequestError,
    LLMServerError,
    LLMTimeoutError,
)

DEFAULT_BASE_URL = "https://api.deepseek.com"
# 注意：deepseek-chat / deepseek-reasoner 的能力差异要写进面试话术 —— 见 README「已知限制」
DEFAULT_MODEL = "deepseek-chat"


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ToolCall:
    """模型请求的一次工具调用。

    ``id`` 必须是**模型给的那个字符串**：助手消息里的 tool_calls[*].id
    与随后 tool 消息的 tool_call_id 必须严格配对，否则服务端 400。
    """

    id: str
    name: str
    arguments_raw: str          # 原始 JSON 字符串（不要在这里解析，解析失败要回喂模型）
    arguments_error: str | None = None   # 预解析失败的原因（演示/测试可预置）

    def to_openai(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments_raw},
        }


@dataclass(slots=True)
class LLMResponse:
    text: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None
    usage: dict[str, int]
    latency_ms: float = 0.0
    model: str = ""

    @property
    def truncated(self) -> bool:
        """输出被 max_tokens 截断 —— 与「正常结束」与「工具调用」是三态，不能混。"""
        return self.finish_reason == "length"

    @property
    def wants_tools(self) -> bool:
        return self.finish_reason == "tool_calls" or bool(self.tool_calls)


@dataclass(slots=True)
class LLMUsage:
    """跨轮累计的用量。面试点：token 是预算，不是日志。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0

    def add(self, usage: dict[str, int]) -> None:
        self.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.completion_tokens += int(usage.get("completion_tokens", 0))
        self.total_tokens += int(usage.get("total_tokens", 0))
        self.cache_hit_tokens += int(usage.get("prompt_cache_hit_tokens", 0))
        self.cache_miss_tokens += int(usage.get("prompt_cache_miss_tokens", 0))
        self.calls += 1


# ---------------------------------------------------------------------------
# 协议：让 Agent 循环不绑死 SDK（测试里塞 FakeLLM）
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMClient(Protocol):
    model: str
    usage: LLMUsage

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse: ...

    async def aclose(self) -> None: ...


# ---------------------------------------------------------------------------
# DeepSeek / OpenAI 兼容实现
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DeepSeekConfig:
    api_key: str = ""
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_seconds: float = 60.0
    max_retries: int = 0            # SDK 层重试关掉：重试策略由我们自己的层掌握
    connect_timeout: float = 5.0

    @classmethod
    def from_env(cls, **overrides: Any) -> "DeepSeekConfig":
        cfg = cls(
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
            model=os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg


def _retry_after(exc: Exception) -> float | None:
    """从 429/503 响应头里取 Retry-After（秒）。"""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    try:
        value = response.headers.get("retry-after")
    except Exception:  # pragma: no cover - 防御性
        return None
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def translate_error(exc: BaseException) -> ConversationalError:
    """把 SDK 异常翻译成本项目语义异常。

    这是「错误分类」在调用层的唯一落点：调用方只看 ``retryable``，
    不用去猜 openai 的异常继承树。
    """
    if isinstance(exc, ConversationalError):
        return exc

    rid = getattr(exc, "request_id", None)

    if isinstance(exc, openai.APITimeoutError):
        # asyncio.timeout() 抛的也是 TimeoutError，一并视为超时
        return LLMTimeoutError("LLM 请求超时", provider_request_id=rid)
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return LLMTimeoutError("LLM 请求超时", provider_request_id=rid)
    if isinstance(exc, openai.APIConnectionError) or isinstance(
        exc, (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError)
    ):
        return LLMConnectionError(f"LLM 连接失败: {exc}", provider_request_id=rid)
    if isinstance(exc, openai.RateLimitError):
        return LLMRateLimitError(
            "LLM 限流 429", status_code=429, wait_seconds=_retry_after(exc), provider_request_id=rid
        )
    if isinstance(exc, openai.AuthenticationError):
        return LLMAuthError("API key 无效或无权限", status_code=getattr(exc, "status_code", None), provider_request_id=rid)
    if isinstance(exc, openai.PermissionDeniedError):
        return LLMAuthError("API key 无权限", status_code=getattr(exc, "status_code", None), provider_request_id=rid)
    if isinstance(exc, openai.InternalServerError):
        return LLMServerError(
            f"LLM 服务端错误: {exc}",
            status_code=getattr(exc, "status_code", None),
            wait_seconds=_retry_after(exc),
            provider_request_id=rid,
        )
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", None)
        if status is not None and status >= 500:
            return LLMServerError(f"LLM 服务端错误 {status}: {exc}", status_code=status, provider_request_id=rid)
        return LLMRequestError(f"LLM 请求非法 {status}: {exc}", status_code=status, provider_request_id=rid)
    if isinstance(exc, openai.APIError):
        # 包含 openai.ResponseValidationError / 流被中断等
        return LLMServerError(f"LLM 协议错误: {exc!r}", provider_request_id=rid)
    return ConversationalError(f"未分类的 LLM 错误: {exc!r}")


class DeepSeekClient:
    """LLMClient 的 DeepSeek 实现。只做一次请求，**不做重试**（重试在 loop 层）。"""

    def __init__(
        self,
        config: DeepSeekConfig | None = None,
        *,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.config = config or DeepSeekConfig.from_env()
        self.model = self.config.model
        self.usage = LLMUsage()
        if client is None:
            if not self.config.api_key:
                raise LLMAuthError(
                    "DEEPSEEK_API_KEY 未设置：请复制 .env.example 为 .env 并填入 key，"
                    "或直接设置环境变量。"
                )
            client = AsyncOpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=httpx.Timeout(
                    self.config.timeout_seconds, connect=self.config.connect_timeout
                ),
                max_retries=self.config.max_retries,
            )
        self._client = client

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0 if temperature is None else temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
            if parallel_tool_calls is not None:
                kwargs["parallel_tool_calls"] = parallel_tool_calls

        started = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - 统一翻译，不吞异常
            raise translate_error(exc) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        choice = resp.choices[0]
        msg = choice.message
        tool_calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments_raw=tc.function.arguments or "",
                )
            )

        usage_dict = resp.usage.model_dump() if resp.usage else {}
        self.usage.add(usage_dict)

        return LLMResponse(
            text=(msg.content or None),
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason,
            usage=usage_dict,
            latency_ms=latency_ms,
            model=getattr(resp, "model", None) or self.model,
        )

    async def aclose(self) -> None:
        await self._client.close()


# ---------------------------------------------------------------------------
# 离线可用：没有任何 key 也能演示整条链路
# ---------------------------------------------------------------------------


@dataclass
class ScriptedLLM:
    """按脚本回放响应的假 LLM —— 用来测循环、预算、终止条件，不发网络请求。

    与真实客户端**同一个协议**，所以测试覆盖的正是生产代码路径。
    ``scripts`` 里每个元素要么是 LLMResponse，要么是要抛出的异常实例。
    """

    scripts: list[Any]
    model: str = "fake-scripted"
    usage: LLMUsage = field(default_factory=LLMUsage)
    calls: list[list[dict[str, Any]]] = field(default_factory=list)

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        if not self.scripts:
            raise AssertionError("ScriptedLLM: 脚本用尽，说明循环多调了一次模型")
        item = self.scripts.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, dict):  # 允许用 dict 快速构造
            item = LLMResponse(**item)
        self.usage.add(item.usage or {})
        return item

    async def aclose(self) -> None:
        return None
