"""评测 runner v0：只测「结果层」，不测轨迹。

用法：
    ./.venv/Scripts/python.exe eval/runner.py              # 跑全部
    ./.venv/Scripts/python.exe eval/runner.py --only case-01
    ./.venv/Scripts/python.exe eval/runner.py --dry-run    # 不调模型，只检查数据集格式

契约（你来实现这四个函数）：
    load_cases(path: Path) -> list[dict]
        读 dataset.jsonl，逐行 json.loads；跳过空行；校验必备字段，缺字段直接报错退出。

    run_case(client, case: dict) -> dict
        调 run_agent 跑这一条，返回 {"answer": str, "latency_ms": float}。
        计时用 time.perf_counter()。

    check(case: dict, result: dict) -> tuple[bool, list[str]]
        三条断言，全部通过才算 PASS：
          A1  must_mention 里的每个字符串都出现在 answer 里
          A2  must_mention_any 里至少一个出现在 answer 里（空列表视为通过）
          A3  must_not_mention 里一个都不许出现；且 latency_ms <= max_latency_ms
        返回 (是否通过, 失败原因列表)。失败原因要写清楚「哪条断言、缺什么」。

    main() -> int
        跑完打印一张表：id / 结果 / 耗时 / 失败原因。
        全部 PASS 返回 0，有任何 FAIL 返回 1（这样以后能直接进 CI）。

验收标准：
    [ ] 5 条 case 能跑完，打印出表格
    [ ] 至少 3 条 PASS
    [ ] 故意把某条 case 的 must_mention 改成一个不可能出现的词，必须看到 FAIL
    [ ] --dry-run 不花钱，能发现 dataset 里字段缺失的行
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SIMPLE = HERE.parent
sys.path.insert(0, str(SIMPLE / "src"))

SYSTEM = """你是企业故障诊断助手。
先用工具获取事实；给出结论时必须引用工具返回的具体字段和数值。
没有证据的部分明确写「未知」，不要编造。"""


def load_cases(path: Path) -> list[dict]:
    """读 jsonl，逐行解析并校验字段。

    示范实现：这是四个函数里最机械的一个，先看懂它，剩下的照这个思路写。
    """
    required = {"id", "task", "must_mention", "must_mention_any",
                "must_not_mention", "max_latency_ms"}
    cases: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:                     # 跳过空行（文件末尾常见）
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path.name}:{lineno} 不是合法 JSON: {exc}") from exc
            missing = required - case.keys()
            if missing:
                raise SystemExit(f"{path.name}:{lineno} 缺字段: {sorted(missing)}")
            cases.append(case)
    return cases


def run_case(client: Any, case: dict) -> dict:
    """跑一条 case，返回 {"answer": str, "latency_ms": float}。"""
    raise NotImplementedError("写我")


def check(case: dict, result: dict) -> tuple[bool, list[str]]:
    """三条断言：A1 必须提到 / A2 至少提一个 / A3 不许提 + 时限。"""
    raise NotImplementedError("写我")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default=str(HERE / "dataset.jsonl"))
    args = parser.parse_args()

    cases = load_cases(Path(args.dataset))
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]
    if args.dry_run or not cases:
        print(f"数据集校验通过，共 {len(cases)} 条")
        return 0

    # TODO: 造 client（load_dotenv + make_client），逐条跑，check，打印表格，统计 PASS/FAIL
    raise NotImplementedError("写我")
def check(case: dict, answer: dict):
    missing = [k for k in case["must_mention"] if k not in answer]


if __name__ == "__main__":
    raise SystemExit(main())
