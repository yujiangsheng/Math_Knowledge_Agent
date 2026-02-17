"""
结果模型 — 把"答案"当作可验证对象

本模块定义了系统的输出数据结构，核心设计原则是：

    **每一个答案都不是单纯的字符串，而是一个可验证的对象。**

结构层次:
    - :class:`VerificationRecord`: 单条验证记录（方法 + 是否通过 + 详情）
    - :class:`StepResult`: 单步执行结果（工具 + 输入 + 输出 + 验证）
    - :class:`FinalResult`: 最终答案（综合置信度 + 完整步骤 + 验证摘要）

设计要点:
    - ``StepResult.success`` / ``StepResult.verified`` 是计算属性，自动判定
    - ``FinalResult.verification_report()`` 生成人类可读的验证日志
    - ``confidence`` 由 Verifier 基于加权策略自动计算
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from math_agent.models.ir import PrecisionType


class VerificationMethod(str, Enum):
    """验证方式"""
    SUBSTITUTION = "substitution"               # 代入校验
    SYMBOLIC_EQUIVALENCE = "symbolic_equivalence"  # 符号等价 simplify(lhs-rhs)==0
    RANDOM_POINT = "random_point"               # 随机点检验
    BOUNDS_CHECK = "bounds_check"               # 界与维度检查
    NUMERICAL_CROSS = "numerical_cross"         # 多引擎数值交叉验证
    FORMAL_PROOF = "formal_proof"               # 形式化证明（Lean/Coq）
    NONE = "none"                               # 未验证


class VerificationRecord(BaseModel):
    """单条验证记录"""
    method: VerificationMethod
    passed: bool
    detail: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class StepResult(BaseModel):
    """单步执行结果"""
    step_id: int
    tool_used: str
    input_expr: str
    output_raw: str = ""
    output_latex: str = ""
    precision: PrecisionType = PrecisionType.EXACT
    error: str | None = None
    verification: list[VerificationRecord] = Field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.error is None

    @property
    def verified(self) -> bool:
        return len(self.verification) > 0 and all(v.passed for v in self.verification)


class FinalResult(BaseModel):
    """最终答案 — 可验证对象"""
    problem: str
    answer: str
    answer_latex: str = ""
    precision: PrecisionType = PrecisionType.EXACT
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="综合置信度 (0~1)",
    )
    steps: list[StepResult] = Field(default_factory=list)
    verification_summary: list[VerificationRecord] = Field(default_factory=list)
    explanation: str = ""
    retries_used: int = 0

    def verification_report(self) -> str:
        """生成验证日志摘要"""
        lines = ["## 验证报告"]
        for v in self.verification_summary:
            status = "✅ 通过" if v.passed else "❌ 失败"
            lines.append(f"- [{v.method.value}] {status}: {v.detail}")
        if not self.verification_summary:
            lines.append("- ⚠️ 未执行任何验证")
        lines.append(f"\n综合置信度: {self.confidence:.0%}")
        return "\n".join(lines)
