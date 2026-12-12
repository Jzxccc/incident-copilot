"""结构化执行事件模型（可观测性的最小内核）。

设计原则：
1. 每个事件都是**扁平的可序列化 dict**，能直接写 jsonl / 上报 trace，不依赖 Agent 内部对象。
2. ``seq`` 单调递增，``run_id`` + ``turn`` + ``step`` 足以把一次运行还原成时间线。
3. 事件只记录**事实**，不记录策略解释 —— 策略解释（为什么停、为什么重试）放在事件的 reason 字段里。
4. 用 ``strict=True`` 构造：字段拼错立刻炸，而不是线上日志静默缺字段。
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

EventType = Literal[
    # 生命周期
    "run_start",
    "turn_start",          # 一次 LLM 调用（+ 随后的工具执行）
    # LLM
    "llm_request",
    "llm_response",
    "llm_error",
    "llm_retry",
    # 工具
    "tool_execution_start",
    "tool_execution_end",
    "tool_batch_start",
    "tool_batch_end",
    # 终止
    "run_end",
]


@dataclass(frozen=True, slots=True)
class Event:
    type: EventType
    run_id: str
    seq: int
    ts: float
    turn: int | None = None
    step: int | None = None
    data: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "type": self.type,
            "run_id": self.run_id,
            "seq": self.seq,
            "ts": self.ts,
        }
        if self.turn is not None:
            d["turn"] = self.turn
        if self.step is not None:
            d["step"] = self.step
        if self.data:
            d["data"] = self.data
        return d


class EventBus:
    """同步事件总线 + 内存保留全部事件。

    面试点：「事件要能在不阻塞执行的前提下落盘 / 上报」。这里同步调用是为了让测试可断言；
    生产里把 sink 换成「写入队列由后台消费」即可，事件结构无需变化。
    """

    def __init__(self, run_id: str | None = None) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._seq = 0
        self._events: list[Event] = []
        # 外部 sink：每个事件 emit 后立刻外发（jsonl / OTLP span / 队列均可）
        self._sink: Callable[[Event], None] | None = None

    def emit(
        self,
        type: EventType,
        *,
        turn: int | None = None,
        step: int | None = None,
        **data: Any,
    ) -> Event:
        event = Event(
            type=type,
            run_id=self.run_id,
            seq=self._seq,
            ts=time.time(),
            turn=turn,
            step=step,
            data={k: v for k, v in data.items() if v is not None},
        )
        self._seq += 1
        self._events.append(event)
        if self._sink is not None:
            try:
                self._sink(event)
            except Exception:  # noqa: BLE001
                # 可观测性不能反过来把主流程搞挂：sink 故障吞掉，事件仍在内存里
                pass
        return event

    @property
    def events(self) -> list[Event]:
        return list(self._events)

    @property
    def last_seq(self) -> int:
        return self._seq

    def since(self, seq: int) -> list[Event]:
        return [e for e in self._events if e.seq >= seq]

    def filter(self, type: EventType) -> list[Event]:
        return [e for e in self._events if e.type == type]

    def sink(self, fn: Callable[[Event], None]) -> None:
        """注册实时外发。只影响**之后**的事件（要补历史用 ``flush_to``）。"""
        self._sink = fn

    def flush_to(self, fn: Callable[[Event], None]) -> None:
        """把已保留的事件按序补发一遍（演示 / 落盘用）。"""
        for e in self._events:
            fn(e)


def dumps_jsonl(event: Event) -> str:
    """演示用：把事件写成一行的 jsonl。"""
    import json

    return json.dumps(event.to_dict(), ensure_ascii=False)
