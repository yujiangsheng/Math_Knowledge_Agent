"""
结构化中间表示 (Intermediate Representation, IR)

本模块定义了数学推理的结构化执行计划，是系统 "可控 + 可审计" 的核心。

设计理念:
    所有数学操作都先转化为 IR，再由 ToolExecutor 统一执行。
    - IR 是可序列化的 JSON 对象，便于持久化和传输
    - 每一步严格绑定一个工具和一条可执行表达式
    - 步骤间通过 depends_on 声明依赖关系，支持并行/串行混合执行
    - 变量域和假设条件显式记录在 assumptions 中

核心类:
    - :class:`PrecisionType`: 精度标注（exact / approx）
    - :class:`ToolName`: 20 种可用工具的枚举
    - :class:`IRStep`: 单个执行步骤
    - :class:`IRPlan`: 完整执行计划
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PrecisionType(str, Enum):
    """精确度类型标注 — 区分精确与近似"""
    EXACT = "exact"         # 有理数、根式、符号解、证明结论
    APPROXIMATE = "approx"  # 浮点数、数值积分、数值求根


class ToolName(str, Enum):
    """可用工具名称"""
    SYMPY_SIMPLIFY = "sympy_simplify"
    SYMPY_SOLVE = "sympy_solve"
    SYMPY_INTEGRATE = "sympy_integrate"
    SYMPY_DIFF = "sympy_diff"
    SYMPY_LIMIT = "sympy_limit"
    SYMPY_SERIES = "sympy_series"
    SYMPY_FACTOR = "sympy_factor"
    SYMPY_EXPAND = "sympy_expand"
    SYMPY_MATRIX = "sympy_matrix"
    SYMPY_SUMMATION = "sympy_summation"
    SYMPY_PRODUCT = "sympy_product"
    SYMPY_COMBINATORICS = "sympy_combinatorics"
    SYMPY_PROBABILITY = "sympy_probability"
    SYMPY_CUSTOM = "sympy_custom"       # 自定义 SymPy 表达式
    NUMERICAL_EVAL = "numerical_eval"   # mpmath / numpy 高精度数值
    NUMERICAL_NSOLVE = "numerical_nsolve"
    NUMERICAL_NINTEGRATE = "numerical_nintegrate"
    NUMERICAL_MONTE_CARLO = "numerical_monte_carlo"
    LEAN_VERIFY = "lean_verify"             # Lean 4 形式化验证
    LEAN_CHECK = "lean_check"               # Lean 4 类型检查


class IRStep(BaseModel):
    """单个 IR 步骤 — 一次工具调用"""
    step_id: int = Field(..., description="步骤序号（从 1 开始）")
    description: str = Field(..., description="此步骤的自然语言描述")
    tool: ToolName = Field(..., description="调用的工具")
    expression: str = Field(..., description="传给工具的可执行表达式（SymPy 语法）")
    assumptions: dict[str, Any] = Field(
        default_factory=dict,
        description="变量域、参数范围等假设条件",
    )
    depends_on: list[int] = Field(
        default_factory=list,
        description="依赖的步骤 ID 列表",
    )
    expected_precision: PrecisionType = Field(
        default=PrecisionType.EXACT,
        description="期望结果精确度",
    )


class IRPlan(BaseModel):
    """完整的 IR 执行计划"""
    problem: str = Field(..., description="原始题目")
    task_type: str = Field(..., description="识别出的题型")
    variables: dict[str, str] = Field(
        default_factory=dict,
        description="变量及其域/范围说明",
    )
    steps: list[IRStep] = Field(default_factory=list, description="结构化步骤列表")
    stop_condition: str = Field(
        default="所有步骤完成且验证通过",
        description="终止条件",
    )

    def to_prompt_str(self) -> str:
        """将 IR 转为可读字符串，用于 LLM 上下文"""
        lines = [
            f"## 解题计划",
            f"**题目**: {self.problem}",
            f"**题型**: {self.task_type}",
            f"**变量**: {self.variables}",
            f"**终止条件**: {self.stop_condition}",
            "",
            "### 步骤",
        ]
        for s in self.steps:
            deps = f" (依赖步骤 {s.depends_on})" if s.depends_on else ""
            lines.append(
                f"  {s.step_id}. [{s.tool.value}] {s.description}{deps}\n"
                f"     表达式: {s.expression}\n"
                f"     精度: {s.expected_precision.value}"
            )
        return "\n".join(lines)
