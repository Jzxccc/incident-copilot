# AI Agent 工程 · 全景与学习地图

> 用途：把「Agent 开发要学什么」拆成分层结构 + 优先级 + 可交付物，作为后续开发与面试复习的索引。
> 配套：`agent-interview-progress.md`（掌握度）、`agent-interview-notes.md`（知识点）。

---

## 0. 三个词先分清（面试第一道坎）

| 词 | 指什么 | 举例 | 常见误用 |
|---|---|---|---|
| **Agent** | 一个系统：模型 + 循环 + 工具 + 上下文 + 控制，能在环境里持续行动直到目标达成 | 你的 Incident Copilot | 把「一次 API 调用」叫 agent |
| **Agent 框架 / Framework** | 提供抽象与组件的库 | LangGraph、AutoGen、CrewAI、OpenAI Agents SDK | 以为框架 = 能力；其实框架只提供胶水 |
| **Runtime** | 真正跑循环、管状态、执行工具、记事件的那部分 | 你的 `agent/loop.py` | 把 runtime 和框架混为一谈 |
| **Harness / Scaffold** | **除模型权重之外的一切**：系统提示、工具集、上下文管理、环境与沙箱、控制回路、反馈信号、可观测与评测 | Codex / Claude Code 的工程主体就是 harness | 以为 harness 只是「外壳」，其实决定上限 |
| **ACI**（Agent-Computer Interface） | 工具与环境的交互面设计：命令粒度、错误信息、分页、dry-run | 给模型设计的 CLI / 文件编辑接口 | 当成普通 API 设计 |

**一句话**：**模型是引擎，harness 是车。** 模型决定下限，harness 决定上限。

---

## 1. 分层架构（从下往上）

```text
L7 产品与安全   审批 / 审计 / 限流 / 成本 / 多租户 / 注入防御
L6 可观测与评测 trace / 指标 / 数据集 / 回归 / LLM-judge
L5 编排          单 agent vs 多 agent / handoff / 子 agent / 状态机
L4 上下文工程    选择 / 裁剪 / 压缩 / 检索(RAG) / 记忆 / 长任务
L3 工具层        schema / 校验 / 权限 / 幂等 / 超时 / 并发 / 沙箱
L2 运行时        循环 / 预算 / 终止 / 错误分类 / 重试 / 检查点
L1 模型接口      Chat Completions / tool calling 协议 / 结构化输出 / 多模态 / 缓存
L0 模型          能力 / 上下文窗口 / token 计费 / 稳定性
```

**每一层都能单独成为面试题。** 学习顺序不要按层号，按「依赖 + 收益」：L1 → L2 → L3 → L4 → L6 → L5 → L7。

---

## 2. Harness 的七个部件（这就是开发清单）

| # | 部件 | 要会什么 | 面试官会怎么问 | 你项目里的位置 |
|---|---|---|---|---|
| 1 | **Instructions** | 角色/约束/输出格式/引用要求；什么该写进 system，什么该用工具约束 | 「你的 system prompt 为什么这么长？」 | `prompts/diagnosis.md` |
| 2 | **Tools / ACI** | 粒度（一个工具做一件事）、命名、参数 schema、**错误信息要可操作**、dry-run、分页 | 「工具返回 10 万字怎么办？」 | `tools/registry.py`、`TOOL_DEFS` |
| 3 | **Context** | 窗口预算、裁剪策略、摘要/compaction、检索时机、记忆分层 | 「长任务跑到第 20 步怎么不爆上下文？」 | 未做（模块 12） |
| 4 | **Environment** | 沙箱、文件系统、终端、网络白名单、资源限制 | 「怎么防止模型把生产库删了？」 | 未做（只读） |
| 5 | **Control** | 状态机、预算（步数/墙钟/token/工具数/重试）、终止原因、错误分类、检查点 | 「它死循环怎么办？」 | `agent/loop.py`、`errors.py` |
| 6 | **Feedback** | 可验证反馈：测试、lint、类型检查、引用校验、对账 | 「模型怎么知道它做对了？」 | 未做（评测缺） |
| 7 | **Observability/Eval** | 事件时间线、trace、指标、golden set、回归 | 「你怎么证明它变好了？」 | `agent/events.py` 部分 |

**判断一个 harness 成熟度，就看这七项缺几项。** 大多数人只做了 1、2、5 的三分之一。

---

## 3. 为什么 harness 决定上限（论据，面试可用）

- 同一模型换 scaffold，在 SWE-bench 这类公开基准上常见十几分差距——工具设计、上下文管理、反馈回路都算在内；
- 模型能力会随时间拉平（都换同一批 API），**能拉开差距的只剩 harness 工程**；
- 业界招聘从「会调 API」转向「会设计 harness」：因为 API 调用已经是商品，harness 是经验。

---

## 4. 知识优先级（面试 ROI 排序）

### P0 —— 不会就挂
- tool calling 协议：`tool_calls` / `tool_call_id` 配对、并行调用、`finish_reason`
- Agent 循环：终止条件、预算、错误分类（可修复 / 致命 / 权限）
- 上下文窗口：token 预算、膨胀、裁剪与摘要
- 评测：为什么要测轨迹、三层指标、golden set
- 结构化输出：json_object vs json_schema strict vs tool strict，客户端校验与 repair

### P1 —— 拉开档次
- RAG 正确姿势：分块、hybrid、rerank、引用、忠实度评测
- 安全：prompt injection、越权、工具结果不可信、审批与审计
- 可观测：trace 该记什么、怎么定位一次失败
- 写操作：幂等键、对账、补偿、检查点恢复

### P2 —— 加分项
- 多 agent：什么时候**不该**用（多数场景不该）
- 编排框架对比：LangGraph vs 自研状态机
- 记忆系统：短期/长期、压缩、遗忘
- MCP：工具服务的标准化协议
- computer use / 浏览器 / 代码执行沙箱

---

## 5. 五阶段路线（每阶段一个可交付物 + 一个面试题）

| 阶段 | 主题 | 交付物 | 对应面试题 | 状态 |
|---|---|---|---|---|
| A | 单 agent 可靠性 | simple 版加固：结构化输出 + 预算 + 错误分类 + 测试 | 「普通循环 vs 生产 runtime」 | 🟨 |
| B | 知识与上下文 | 诊断知识库：分块 + hybrid 检索 + 引用 + 上下文压缩 | 「RAG 检索准为什么答案还错」 | ⬜ |
| C | 评测与可观测 | `dataset.jsonl`(≥30) + `runner.py` + 报告（三层指标） | 「怎么评测 agent 而不只是答案」 | ⬜ |
| D | 写操作与世界交互 | `restart_pod` + 幂等键 + 对账 + 检查点恢复 | 「恢复时怎么不重复调用工具」 | ⬜ |
| E | 编排与多 agent | 一页决策文档：什么时候上多 agent | 「何时用 LangGraph」 | ⬜ |

**顺序不能乱**：C 不完成，B/D/E 都无法证明有效。

---

## 6. 术语表（面试高频）

agent / workflow / chain · tool calling / function calling · parallel tool calls · structured output / constrained decoding · context window / context rot · compaction / summarization · RAG / chunking / embedding / rerank / hybrid / RRF · recall@k / MRR / nDCG · golden set / regression · trajectory / trace / span · LLM-as-judge · pass@k · budget / deadline / termination reason · idempotency key / reconcile · checkpoint / resume · sandbox · prompt injection / tool poisoning · MCP · subagent / handoff / orchestrator · reward hacking / Goodhart · hallucination / grounding / citation validity · harness / scaffold / ACI

---

## 7. 不要学什么（省时间）

- **别一上来啃 LangChain 全家桶**：抽象层会遮住原理，先手写 200 行再回头看框架；
- **别背 prompt 技巧清单**：不稳定、不可迁移，用评测代替手感；
- **别急着上多 agent**：单 agent + 好工具 + 好评测，先证明单 agent 不够；
- **别迷信向量库**：先 BM25 + 评测，再决定要不要 embedding；
- **别追框架版本**：协议层（OpenAI 兼容 + MCP）比框架生命周期长。

---

## 8. 与进度表模块的映射

| 全景层 | 进度表模块 |
|---|---|
| L1 模型接口 | 模块 0、模块 9 |
| L2 运行时 | 模块 1、模块 6 |
| L3 工具层 | 模块 2 |
| L4 上下文 | 模块 5、模块 12 |
| L5 编排 | 模块 10、模块 11 |
| L6 评测 | 模块 4、模块 7 |
| L7 安全 | 未列（需补：注入、越权、审批） |
| 检查点 | 模块 3 |
| Coding Agent | 模块 8 |
