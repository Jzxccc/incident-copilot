# AI Agent 学习与实战计划

> 从基础 Tool Calling 走向可靠的 Agent 应用，再进阶 AI Coding Agent

## 一、当前进度与学习目标

- **已掌握**：基础模型调用、Tool Calling、基础 Agent 循环、基础 RAG。
- **待补齐**：系统化异常处理、RAG 自动评测、状态持久化与恢复、固定评测集。
- **目标优先级**：1）AI Agent 应用开发工程师；2）AI Coding Agent 工程师。
- **学习原则**：跳过已掌握的基础模块，以可运行项目、自动化测试和可量化验收为主；先构建可靠的单 Agent 工作流，不为复杂而堆叠多 Agent。

## 二、下一阶段路线图

### 阶段 1：Agent 执行可靠性

异常分类、超时、有限重试、退避、停止条件、执行预算、工具权限和结构化日志。

### 阶段 2：状态持久化与任务恢复

保存任务状态与检查点，支持暂停、恢复和人工审批；验证恢复时不会无条件重复执行已完成步骤。

### 阶段 3：自动化评测与 RAG 改进

建立固定数据集，评测任务成功率、工具调用准确率、引用有效率、恢复成功率、耗时和成本。

### 阶段 4：AI Coding Agent 专项

将执行层迁移到代码仓库任务，增加仓库上下文、代码修改、测试执行、有限修复循环、Git 工作区隔离和沙箱。

**推荐技术栈**：Python、FastAPI、Pydantic、pytest；工作流可采用 LangGraph；持久化先用 SQLite 验证，再按需要迁移 PostgreSQL。RAG 复用已有实现，重点补评测。

## 三、首个实战项目：Incident Copilot

**项目目标**：构建一个可恢复、可评测的企业故障诊断助手。用户描述服务故障后，Agent 检索内部运维文档、调用模拟的只读诊断工具，形成有依据的排查报告，并在中断后恢复任务。

> ⚠️ 第一版禁止真实生产写操作，例如重启服务、修改配置或删除数据。先用模拟工具验证执行可靠性。

### 核心执行流程

1. **接收任务**：创建 `task_id`，记录目标和任务状态。
2. **检索知识库**：复用已有 RAG，保留文档来源标识。
3. **调用只读诊断工具**：查询模拟服务状态、错误日志和指标摘要。
4. **检查并持久化**：保存步骤、工具结果、当前状态和检查点。
5. **输出报告**：列出可能原因、证据、排查建议、引用来源和执行记录。

## 四、建议代码结构

```text
incident-copilot/
├── pyproject.toml
├── README.md
├── .env.example
├── src/incident_copilot/
│   ├── api/routes.py
│   ├── agent/
│   │   ├── graph.py
│   │   ├── state.py
│   │   ├── runtime.py
│   │   └── errors.py
│   ├── tools/
│   │   ├── registry.py
│   │   └── diagnostics.py
│   ├── retrieval/
│   │   ├── retriever.py
│   │   └── citations.py
│   ├── persistence/
│   │   ├── repository.py
│   │   └── checkpoints.py
│   ├── evaluation/
│   │   ├── dataset.jsonl
│   │   ├── runner.py
│   │   └── metrics.py
│   └── prompts/diagnosis.md
└── tests/
    ├── unit/
    ├── integration/
    └── evaluation/
```

建议按阶段创建文件，不必第一天建完所有目录。先把执行循环、错误分类、执行事件和测试做扎实，再接入 RAG 与持久化。

## 五、10 天实施计划

| 天 | 任务 | 要点 |
|---|---|---|
| 第 1 天 | 搭建 Agent Runtime | 将现有循环独立成模块，定义最大步数、总耗时、工具调用预算、终止条件和结构化执行事件。 |
| 第 2 天 | 异常分类与恢复策略 | 区分临时网络错误、超时、无效参数、权限拒绝和不可恢复错误；增加有限重试与退避。 |
| 第 3 天 | 诊断工具与权限约束 | 实现 `get_service_status`、`get_recent_errors`、`get_metric_summary` 等模拟只读工具，并校验参数和权限。 |
| 第 4 天 | 接入 RAG 与报告格式 | 复用现有检索，保留来源标识；报告中区分证据、推测和未知信息。 |
| 第 5 天 | 任务状态与检查点 | 定义 `task_id`、`status`、`current_step`、`tool_results`、`retry_count`、`updated_at` 等字段。 |
| 第 6 天 | 暂停与恢复 | 在关键执行边界保存状态；模拟进程中断后从有效检查点继续，避免无条件重复执行。 |
| 第 7 天 | 固定评测集 | 编写至少 30 个案例，覆盖正常故障、信息不足、工具失败、无相关文档、权限拒绝和任务超限。 |
| 第 8 天 | 自动化评测与回归 | 统计任务成功率、工具选择和参数准确率、引用有效率、恢复成功率、耗时和 token 成本。 |
| 第 9 天 | 集成与故障注入测试 | 模拟超时、连续失败、重复请求、恢复失败和空检索结果。 |
| 第 10 天 | 交付项目 | 完成 API、README、测试报告、架构图、演示案例和已知限制说明。 |

## 六、首个核心代码：带超时与有限重试的工具执行器

```python
import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


class RetryableToolError(Exception):
    """工具发生了可重试的临时故障。"""


class ToolTimeoutError(Exception):
    """工具执行超时。"""


async def execute_tool(
    operation: Callable[[], Awaitable[T]],
    *,
    timeout_seconds: float = 10,
    max_attempts: int = 3,
) -> T:
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    for attempt in range(max_attempts):
        try:
            async with asyncio.timeout(timeout_seconds):
                return await operation()

        except TimeoutError as exc:
            error = ToolTimeoutError(
                f"Tool timed out after {timeout_seconds}s"
            )
            if attempt == max_attempts - 1:
                raise error from exc

        except RetryableToolError:
            if attempt == max_attempts - 1:
                raise

        delay = min(0.5 * (2 ** attempt), 4.0)
        await asyncio.sleep(delay + random.uniform(0, 0.1))

    raise RuntimeError("Unreachable")
```

> **注意**：这是工具执行器的起点，不是完整 Runtime。外层还需要全局步骤/耗时预算、错误分类、结构化日志和权限校验。仅对明确可重试的失败重试；涉及外部副作用时，需要考虑幂等键和重复执行风险。

## 七、验收标准

| 验收项 | 通过标准 |
|---|---|
| Agent 终止 | 超过最大步数或总耗时后明确失败或结束，不无限循环。 |
| 异常处理 | 可重试错误最多执行 3 次；不可重试错误不盲目重试。 |
| 工具安全 | 工具参数经过校验；越权调用被拒绝；第一版没有写操作工具。 |
| 状态恢复 | 至少 10 个中断恢复测试通过；已完成步骤按设计复用，不无条件重跑。 |
| 评测集 | 至少 30 条固定案例并进行版本管理。 |
| 回归测试 | 代码修改后自动运行测试并输出指标。 |
| 任务成功率 | 清晰定义的测试案例达到至少 85%，并人工抽查失败案例。 |
| 引用有效率 | 报告中的文档引用可定位到实际检索片段。 |
| 可观测性 | 每个任务能追踪执行步骤、工具调用、耗时、重试和最终状态。 |
| 交付 | 新环境可按 README 启动服务、运行测试并复现评测结果。 |

> 评测集建议拆分为 20 条开发调试样本和 10 条留出的验证样本。不要反复根据验证集调整 Prompt，否则指标会过于乐观。
> RAG 指标可参考 [Ragas 文档](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/)。

## 八、面试题与回答要点

### 1. 普通 Tool Calling 循环和生产级 Agent Runtime 有什么区别？

生产级 Runtime 有明确状态、停止条件、全局预算和工具预算；能区分错误、控制权限、追踪执行过程，并测试失败路径。

### 2. 为什么不能对所有工具错误重试？

参数错误和权限拒绝通常重试无效；超时不代表外部操作未执行。有副作用的操作需考虑幂等键、状态查询或补偿机制。

### 3. Agent 状态持久化和聊天历史保存有什么区别？

聊天历史只保存对话；执行状态还要保存当前节点、工具结果、待执行步骤、重试次数和恢复所需上下文。

### 4. 如何避免恢复时重复调用工具？

定义状态迁移和检查点，在工具调用前后保存状态。外部副作用需要幂等、去重或事务协作，单靠检查点不能保证 exactly-once。

### 5. 如何评测 Agent，而不只是评测最终回答？

评测任务完成度、工具选择和参数、执行合规性、引用有效性、恢复成功率、延迟与成本；结合确定性断言和模型裁判。

### 6. RAG 检索准确，为什么最终回答仍不可靠？

模型可能忽略证据、错误归纳、混淆文档版本或把推测当事实。应分别评测检索质量、忠实度和引用有效性，并测试无证据场景。

### 7. 什么时候用 LangGraph，什么时候自己写状态机？

简单短流程可以自己实现；复杂分支、循环、检查点、暂停恢复和人工介入可考虑 LangGraph。无论采用何种方案，都要理解状态与失败语义。

### 8. 从故障诊断 Agent 迁移到 Coding Agent 需要什么？

增加仓库上下文、代码变更与校验、测试执行、错误反馈修复、Git 工作区隔离、命令沙箱、权限审批和真实任务评测。

## 九、进入 AI Coding Agent 的下一步

1. 输入有明确验收条件的开发任务。
2. 读取指定仓库文件和测试。
3. 生成修改计划并限制可访问目录。
4. 在隔离工作区中修改代码。
5. 运行测试并解析失败信息。
6. 限制自动修复轮数，超限则停止并生成诊断报告。
7. 输出 diff、测试结果和待人工审核的变更。

## 十、今天就开始：第一个工作单元

先完成 `runtime.py`、错误分类、执行事件模型，以及以下 5 个测试：

- 正常执行成功。
- 工具超时后按策略处理。
- 可重试错误最多尝试 3 次。
- 不可重试错误不会被重复调用。
- 超过最大尝试次数后明确失败。

完成这一层后，再接入已有的 RAG 与 Tool Calling。每项能力都应有测试证据，而不是只验证 Agent 能否成功回答一次。

## 参考资料

- [LangGraph 文档](https://docs.langchain.com/oss/python/langgraph/overview)
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/)
- [Ragas 评测指标](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/)
