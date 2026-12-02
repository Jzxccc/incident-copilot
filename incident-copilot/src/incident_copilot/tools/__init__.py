"""工具层。导入 diagnostics 会完成 3 个只读工具注册（注册发生在模块 import 期）。"""

from .registry import (  # noqa: F401
    RegisteredTool,
    ToolCallResult,
    ToolContext,
    ToolRegistry,
    ToolSpec,
    execute_many,
    execute_one,
    registry,
)

# 触发内置工具注册
from . import diagnostics  # noqa: E402,F401

__all__ = [
    "RegisteredTool",
    "ToolCallResult",
    "ToolContext",
    "ToolRegistry",
    "ToolSpec",
    "execute_many",
    "execute_one",
    "registry",
    "diagnostics",
]
