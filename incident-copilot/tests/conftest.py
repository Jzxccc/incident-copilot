"""pytest 引导：把 src/ 加进 sys.path，并给出共用的测试夹具。

刻意不用 pytest-asyncio —— 每个 async 测试自己 asyncio.run()，
所以只要装了 pytest 就能跑，新人 clone 下来零配置。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def run(coro):
    """同步地跑一个协程（测试里用）。"""
    return asyncio.run(coro)


@pytest.fixture()
def fresh_world():
    """每个用例拿一份干净的模拟世界（含故障注入钩子）。"""
    from incident_copilot.tools import diagnostics

    diagnostics.world.__init__()
    yield diagnostics.world
    diagnostics.world.__init__()
