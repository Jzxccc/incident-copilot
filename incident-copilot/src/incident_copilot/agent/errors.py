"""错误分类：基础层只做一件事 —— **把 SDK 的异常翻译成可判断的调用层语义**。

这里故意**不**做重试策略。原因：
    错误分类属于「传输层」，而「这次调用是否已产生副作用」属于「调用上下文」。
    重试决策需要两者结合，所以决策留在 loop.py / registry.py，异常只携带事实。

分类维度（与 notes 2.1 对齐，只取调用层需要的那部分）：
    retryable           —— 这次失败是否可能自己好？（未知网络错误、超时、限流、5xx 是）
    status_code         —— 便于日志与告警聚合
    wait_seconds        —— 服务端建议的退避时长（Retry-After 头）
"""

from __future__ import annotations


class ConversationalError(Exception):
    """本项目所有 LLM / 工具错误的基类。

    面试点：区分「可预期错误」（限流、超时、格式不对 —— 走退避/降级/回喂）
    与「不可预期错误」（代码 bug —— 直接炸栈，不要用 except Exception 兜住）。
    """

    code: str = "conversational_error"
    retryable: bool = False
    status_code: int | None = None
    wait_seconds: float | None = None

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        wait_seconds: float | None = None,
        provider_request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.wait_seconds = wait_seconds
        self.provider_request_id = provider_request_id


class LLMTimeoutError(ConversationalError):
    """模型调用超时 —— 对只读的 LLM 请求来说可以重试（不是副作用操作）。"""

    code = "llm_timeout"
    retryable = True


class LLMConnectionError(ConversationalError):
    """连接层失败（DNS / 连接被拒 / 连接重置）—— 请求大概率没到服务端，可重试。"""

    code = "llm_connection"
    retryable = True


class LLMRateLimitError(ConversationalError):
    code = "llm_rate_limit"
    retryable = True


class LLMServerError(ConversationalError):
    code = "llm_server"
    retryable = True


class LLMAuthError(ConversationalError):
    """401/403 —— 重试无意义，说明配置或 key 有问题。"""

    code = "llm_auth"
    retryable = False


class LLMRequestError(ConversationalError):
    """4xx 参数类错误（上下文超长、模型名不存在等）—— 重试无意义，应改请求。"""

    code = "llm_request"
    retryable = False


class ToolNotFoundError(ConversationalError):
    """模型幻觉出了一个不存在的工具名 —— 不是崩溃，而是**可回喂**的失败。"""

    code = "tool_not_found"
    retryable = False


class ToolValidationError(ConversationalError):
    """工具参数校验失败 —— 把校验信息回喂给模型重新生成参数。"""

    code = "tool_validation"
    retryable = False


class ToolPermissionError(ConversationalError):
    """越权调用（只读白名单外、路径越界等）—— 拒绝并记录，绝不重试。"""

    code = "tool_permission"
    retryable = False


class ToolTimeoutError(ConversationalError):
    """工具执行超时。

    notes 2.2 的结论：超时 = 「我不知道外面发生了什么」。
    因此这里 **retryable=False**，除非调用方显式给出幂等保证才允许重试。
    """

    code = "tool_timeout"
    retryable = False


class ToolExecutionError(ConversationalError):
    """工具内部错误。默认不可重试，除非工具声明了 retryable。"""

    code = "tool_execution"
    retryable = False


class AgentBudgetExceeded(ConversationalError):
    """预算耗尽（步数 / 耗时 / 工具调用次数 / token）—— 明确的终止原因，不是崩溃。"""

    code = "budget_exceeded"
    retryable = False
