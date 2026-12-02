"""Incident Copilot —— 可恢复、可评测的企业故障诊断 Agent。

当前阶段（第 0 层：基础调用层）包含：
    agent/llm.py        DeepSeek（OpenAI 兼容）客户端：超时 / 错误翻译 / 截断 / 用量
    agent/loop.py       Tool Calling 循环：预算 / 终止原因 / 并行调用 / 失败降级
    agent/events.py     结构化执行事件
    agent/errors.py     错误分类（只携带事实，不做重试决策）
    tools/registry.py   工具注册与安全执行：校验 / 权限 / 超时 / 并发 / 回喂
    tools/diagnostics.py 3 个只读诊断工具 + 故障注入

下一层（执行可靠性 / 持久化 / 评测）会在这层之上叠加，见 README。
"""

__version__ = "0.1.0"
