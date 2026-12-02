# incident-copilot-simple

一个文件讲清四件事：**基础模型调用 + Tool Calling + Agent 循环 + 基础 RAG（含引用来源）**。

```text
src/agent.py       约 230 行，全部代码都在这里
demo.py            演示（默认离线，不联网不花钱）
tests/test_agent.py 6 个测试
```

## 快速开始

```powershell
cd incident-copilot-simple

uv venv --python 3.13 .venv
uv pip install --python .\.venv\Scripts\python.exe openai httpx python-dotenv pytest

.\.venv\Scripts\python.exe -m pytest tests      # 6 passed
.\.venv\Scripts\python.exe demo.py              # 离线演示，打印工具调用过程
```

真调 DeepSeek：在本目录建 `.env`，写入 `DEEPSEEK_API_KEY=sk-xxx`，然后

```powershell
.\.venv\Scripts\python.exe demo.py --live
```

## 四个部分分别在哪

| 能力 | 函数 | 要点 |
|---|---|---|
| 基础模型调用 | `make_client()` / `ask()` | DeepSeek 用 OpenAI 兼容接口，改 `base_url` 即可 |
| Tool Calling | `TOOL_DEFS` / `run_tool()` | 工具返回**字符串**；出错也返回 JSON，不抛异常 |
| Agent 循环 | `run_agent()` | 发消息 → 有 `tool_calls` 就执行并回填 → 再发消息；`max_steps` 兜底 |
| 基础 RAG | `search_docs()` | 按关键词重叠打分，返回 `{source, text}`；换向量检索只改这一个函数 |

## 读的时候只需要记住三个点

**1. 消息必须配对**

模型返回 `tool_calls` 时，先把助手消息原样存进去，再为**每一个** `tool_call` 追加一条
`role="tool"` 消息。少一条，下一次请求直接 400。

```python
messages.append(msg.model_dump(exclude_none=True))      # 助手消息（带 tool_calls）
for tc in msg.tool_calls:
    messages.append({"role": "tool", "tool_call_id": tc.id, "content": run_tool(...)})
```

**2. 错误也是消息**

参数错、工具不存在，都不让程序崩，而是变成一段 JSON 回给模型，模型看着错误自己改参。
这就是 Tool Calling 比"让模型输出 JSON 再解析"强的地方。

**3. 循环必须有终点**

`max_steps` 用完就返回明确的失败文本，不会无限转。

## 和 `incident-copilot/` 的关系

| | simple（本目录） | incident-copilot |
|---|---|---|
| 代码量 | 1 个文件约 230 行 | 6 个模块 |
| 已实现 | 上面四样 | 再加：错误分类、预算（步数/耗时/token/工具数）、10 种终止原因、事件时间线、并发与超时控制 |
| 测试 | 6 个 | 54 个 |
| 用途 | **先读这个**，建立主线 | 进阶参考，不用一次读懂 |

先读 simple，把主线摸清；等需要"让它在生产里不出事"时，再去看 incident-copilot 里对应的问题是怎么解
（笔记第 10 节有对照）。
