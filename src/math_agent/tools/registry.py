"""
工具注册表 (Tool Registry) — 单例模式

管理系统中所有可用数学工具的注册、查找与调用。

设计说明:
    - 使用单例模式 (__new__) 确保全局唯一的注册表实例
    - 工具在 ToolExecutor 初始化时自动注册（CAS + 数值 + Lean）
    - 每个工具包含：名称、执行函数、描述、默认精度

核心类:
    - :class:`ToolOutput`: 工具执行输出（结果 + LaTeX + 精度 + 错误信息）
    - :class:`ToolInfo`: 已注册工具的元信息
    - :class:`ToolRegistry`: 工具注册表（单例）
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Protocol

from math_agent.models.ir import PrecisionType

logger = logging.getLogger(__name__)


class ToolFunc(Protocol):
    """工具函数签名"""
    def __call__(self, expression: str, **kwargs: Any) -> "ToolOutput": ...


class ToolOutput:
    """工具执行输出"""

    def __init__(
        self,
        result: str,
        latex: str = "",
        precision: PrecisionType = PrecisionType.EXACT,
        raw_obj: Any = None,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.result = result
        self.latex = latex
        self.precision = precision
        self.raw_obj = raw_obj
        self.error = error
        self.metadata = metadata or {}

    @property
    def success(self) -> bool:
        return self.error is None

    def __repr__(self) -> str:
        if self.error:
            return f"ToolOutput(error={self.error!r})"
        return f"ToolOutput(result={self.result!r}, precision={self.precision.value})"


class ToolInfo:
    """已注册工具的元信息"""

    def __init__(
        self,
        name: str,
        func: Callable[..., ToolOutput],
        description: str = "",
        default_precision: PrecisionType = PrecisionType.EXACT,
    ):
        self.name = name
        self.func = func
        self.description = description
        self.default_precision = default_precision


class ToolRegistry:
    """工具注册表 — 单例"""

    _instance: ToolRegistry | None = None
    _tools: dict[str, ToolInfo]

    def __new__(cls) -> ToolRegistry:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._tools = {}
        return cls._instance

    def register(
        self,
        name: str,
        func: Callable[..., ToolOutput],
        description: str = "",
        default_precision: PrecisionType = PrecisionType.EXACT,
    ) -> None:
        self._tools[name] = ToolInfo(name, func, description, default_precision)
        logger.debug("Registered tool: %s", name)

    def get(self, name: str) -> ToolInfo | None:
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def has(self, name: str) -> bool:
        return name in self._tools

    def reset(self) -> None:
        """Reset registry (for testing)."""
        self._tools.clear()
