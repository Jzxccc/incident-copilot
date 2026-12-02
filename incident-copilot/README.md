# Incident Copilot

企业故障诊断 Agent 的学习/实战工程。按「先基础、再可靠性」的顺序推进：

| 层 | 内容 | 状态 |
|---|---|---|
| 基础层（当前） | 模型调用（DeepSeek / OpenAI 兼容）、Tool Calling、Agent 循环、执行事件 | ✅ 54 个离线测试通过 |
| 执行可靠性（下一步） | 检查点与恢复、评测集与回归、故障注入 | ⬜ 计划中 |

> ⚠️ 第一版禁止任何真实生产写操作：所有工具都是模拟只读工具。

## 目录结构

```text
incident-copilot/
├── pyproject.toml
├── .env.example                 # DEEPSEEK_API_KEY 模板
├── .venv/                       # 独立虚拟环境（git 忽略）
└── src/incident_copilot/
    ├── agent/
    │   ├── llm.py               # DeepSeek(OpenAI 兼容)：超时 / 错误翻译 / 截断 / 用量
    │   ├── loop.py              # Agent 循环：预算 / 终止原因 / 并行调用 / 失败降级
    │   ├── events.py            # 结构化执行事件（可观测性内核）
    │   └── errors.py            # 错误分类：只携带事实，不做重试决策
    ├── tools/
    │   ├── registry.py          # 工具注册 + 安全执行：校验 / 权限 / 超时 / 并发 / 错误回喂
    │   └── diagnostics.py       # 3 个只读诊断工具 + 故障注入钩子
    ├── prompts/diagnosis.md
    └── demo.py                  # 事件时间线演示
└── tests/
    ├── unit/                    # 循环 / 工具执行 / LLM 客户端（全部离线）
    └── integration/             # 内置工具 + 故障注入的端到端
```

## 快速开始（Windows）

```powershell
cd incident-copilot

# 1) 创建独立环境并安装
uv venv --python 3.13 .venv
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"

# 2) 跑测试（不发网络请求）
.\.venv\Scripts\python.exe -m pytest

# 3) 离线演示：固定剧本回放，看到完整消息配对与事件时间线
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m incident_copilot.demo --offline

# 4) 真实调用 DeepSeek
Copy-Item .env.example .env      # 填入 DEEPSEEK_API_KEY
.\.venv\Scripts\python.exe -m incident_copilot.demo "checkout 接口变慢，错误率上升，帮我排查"
```

没有 key 时第 4 步会自动降级到离线剧本并打印警告。

## 这一层处理了哪些「基础但容易漏」的问题

### Tool Calling 的协议正确性（漏一个就 400）

| 约束 | 处理位置 |
|---|---|
| assistant 消息保留了模型给的 `tool_calls`（含 `id` 与原始 `arguments` 字符串） | `loop._assistant_message` |
| **每个** `tool_call` 都有一条 `role=tool` 的 `tool_call_id` 配对消息 | `loop.run` |
| 参数解析失败 / 工具不存在 / 越权 / 预算不足，也照样生成 tool 消息（内容是结构化错误） | `registry.error_content`、`loop` |
| 并行 tool calls 结果**保序** | `registry.execute_many` |

### 终止原因是枚举，不是「循环跑完了」

`StopReason`：`completed` / `max_steps` / `deadline` / `budget_tokens` / `budget_tools` /
`truncated` / `empty_response` / `llm_failed` / `tool_crash` / `invalid_tool_requests`，每种都有单元测试。

- `finish_reason=length` 是**截断**不是完成；重问只会再截断一次，直接失败。
- 工具抛**未预期异常**（bug）→ `tool_crash` 终止整次运行，不伪造「工具失败」。
- 可预期的工具失败（参数、权限、业务拒绝）→ **回喂模型**，由模型自己纠正。
- 同工具 + 同参数反复调用 → 超过 `max_identical_calls` 后不再执行，防原地打转。

### 错误分类：事实与决策分离

`errors.py` 只记录 `retryable` / `status_code` / `wait_seconds`；决策在这两处：
- LLM 层（无副作用）：`retryable` → 指数退避 + 抖动，尊重 `Retry-After`，且退避不得越过总预算。
- 工具层：`exc.retryable and attempts < limit and spec.read_only`。超时**默认不重试**；
  只读是这里能重试的前提，**不是通例**。

### 工具执行的 8 道关

工具存在 → 权限 → JSON 解析 → JSON Schema 校验（`additionalProperties=False`）→
超时（且不超过运行剩余预算）→ 有限重试 → 结果截断 → 并发上限 / 同键串行。

## 已知限制

1. LLM 重试次数与工具重试次数分开计，极端情况一轮内总尝试次数会被放大 → 待加「总尝试预算」。
2. `max_tokens` 截断后不续写，直接以 `truncated` 结束。
3. 只适配 `deepseek-chat`；`deepseek-reasoner` 的 `reasoning_content` 与多轮 tool calling 未验证。
4. `parallel_tool_calls` 未显式下发（DeepSeek 侧不支持该参数），循环本身可处理 N 个 tool calls。
5. 未做上下文裁剪/压缩，只有单条工具结果截断。
6. 未做持久化：`RunResult.messages` 即将来检查点要序列化的完整状态。

## 测试

`54 passed`，全部离线：

- 协议：id 一一配对 / 保序 / 非法调用也必须有 tool 消息 / 错误回喂后模型能纠正
- 终止：10 种 `StopReason` 各自可触发
- 工具：正常执行、超时不重试、可重试最多 3 次、不可重试只调 1 次、超限明确失败、
  幻觉工具名、参数校验、JSON 解析失败、越权在校验前拦截、结果截断、并行保序、
  并发上限、同键串行、未知异常穿透
- LLM 客户端：`httpx.MockTransport` 触发 openai SDK 的真实异常链路，
  验证 401/403/429/5xx/400/超时/连接的翻译与 `Retry-After` 解析
- 集成：内置工具端到端、故障注入（超时/可重试/崩溃）、白名单（不可能调用未注册工具）
