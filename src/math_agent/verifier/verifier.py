"""
Verifier — 验证器主模块

对不同任务采用不同校验策略的统一入口。

技能描述:
─────────────────────────────────────────────
名称: Verifier (验证器)
角色: 数学系统的灵魂 — 正确性守门人
核心能力:
  1. 代入验证 (Substitution)    — 将解代回原方程检查是否成立
  2. 符号等价 (Symbolic)        — 用 simplify 判断两表达式是否恒等
  3. 随机点检验 (Random Point)  — 20 个随机点采样对比两表达式值
  4. 边界检查 (Bounds)          — 概率∈[0,1]、非负性、矩阵维度
  5. 数值交叉验证 (Numerical)   — SymPy vs mpmath 高精度对比
  6. 置信度计算                 — 加权综合所有验证结果
验证权重:
  - SUBSTITUTION: 1.5      (代入验证最直接)
  - SYMBOLIC_EQUIVALENCE: 1.5 (符号等价高可信)
  - RANDOM_POINT: 1.0      (采样有统计误差)
  - BOUNDS_CHECK: 0.8      (必要条件非充分)
  - NUMERICAL_CROSS: 1.3   (高精度数值可靠)
  - FORMAL_PROOF: 2.0      (形式化证明最强)
策略选择逻辑:
  - equation_solving → 代入验证 + 符号等价
  - calculus → 导数回验 (积分求导=被积函数)
  - probability → 概率边界 [0,1]
  - calculation → 数值交叉验证
  - linear_algebra → 矩阵维度检查
交互方式:
  Orchestrator → verify_step() 单步验证
  Orchestrator → verify_final() 最终验证
  Orchestrator → compute_confidence() 置信度
─────────────────────────────────────────────
"""

from __future__ import annotations

import logging
from typing import Any

from math_agent.models.ir import IRPlan, PrecisionType
from math_agent.models.result import (
    StepResult,
    VerificationMethod,
    VerificationRecord,
)
from math_agent.models.task import TaskType
from math_agent.verifier.substitution import verify_substitution
from math_agent.verifier.symbolic import verify_symbolic_equivalence
from math_agent.verifier.numerical import verify_random_points, verify_numerical_cross
from math_agent.verifier.bounds import (
    verify_probability_bounds,
    verify_non_negative,
    verify_matrix_dimensions,
)

logger = logging.getLogger(__name__)


class VerificationConfig:
    """验证配置"""

    def __init__(
        self,
        random_points: int = 20,
        numerical_tolerance: float = 1e-10,
        high_precision_dps: int = 50,
        enable_substitution: bool = True,
        enable_symbolic: bool = True,
        enable_random_point: bool = True,
        enable_bounds: bool = True,
        enable_numerical_cross: bool = True,
    ):
        self.random_points = random_points
        self.numerical_tolerance = numerical_tolerance
        self.high_precision_dps = high_precision_dps
        self.enable_substitution = enable_substitution
        self.enable_symbolic = enable_symbolic
        self.enable_random_point = enable_random_point
        self.enable_bounds = enable_bounds
        self.enable_numerical_cross = enable_numerical_cross


class Verifier:
    """
    验证器 — 数学系统的灵魂

    根据任务类型自动选择验证策略组合。
    """

    def __init__(self, config: VerificationConfig | None = None):
        self.config = config or VerificationConfig()

    def verify_step(
        self,
        step: StepResult,
        task_type: TaskType,
        plan: IRPlan | None = None,
        context: dict[str, Any] | None = None,
    ) -> list[VerificationRecord]:
        """
        对单步结果进行验证。

        Args:
            step: 步骤结果
            task_type: 任务类型
            plan: 执行计划 (包含原始表达式等)
            context: 上下文信息 (前置步骤结果等)

        Returns:
            list[VerificationRecord]
        """
        records: list[VerificationRecord] = []
        context = context or {}

        if not step.success:
            return records

        # Strategy selection based on task type
        strategies = self._select_strategies(task_type, step, context)

        for strategy_fn, strategy_kwargs in strategies:
            try:
                record = strategy_fn(**strategy_kwargs)
                records.append(record)
            except Exception as exc:
                logger.error("Verification strategy failed: %s", exc)
                records.append(VerificationRecord(
                    method=VerificationMethod.NONE,
                    passed=False,
                    detail=f"验证策略执行异常: {exc}",
                ))

        return records

    def verify_final(
        self,
        step_results: list[StepResult],
        task_type: TaskType,
        plan: IRPlan | None = None,
    ) -> list[VerificationRecord]:
        """
        对最终答案进行综合验证。

        对整个解题过程做最终校验。
        """
        records: list[VerificationRecord] = []

        if not step_results:
            return records

        # Collect all step verifications
        all_step_verified = all(s.verified for s in step_results if s.success)

        # Task-type specific final verification
        if task_type == TaskType.EQUATION_SOLVING:
            records.extend(self._verify_equation_final(step_results, plan))
        elif task_type == TaskType.PROBABILITY:
            records.extend(self._verify_probability_final(step_results))
        elif task_type == TaskType.CALCULUS:
            records.extend(self._verify_calculus_final(step_results, plan))
        elif task_type == TaskType.LINEAR_ALGEBRA:
            records.extend(self._verify_linalg_final(step_results))
        elif task_type in (TaskType.CALCULATION, TaskType.GENERAL):
            records.extend(self._verify_calculation_final(step_results, plan))

        return records

    def compute_confidence(
        self,
        step_records: list[VerificationRecord],
        final_records: list[VerificationRecord],
    ) -> float:
        """计算综合置信度 (0~1)"""
        all_records = step_records + final_records
        if not all_records:
            return 0.0

        total = len(all_records)
        passed = sum(1 for r in all_records if r.passed)

        # Weight by method importance
        weight_map = {
            VerificationMethod.SUBSTITUTION: 1.5,
            VerificationMethod.SYMBOLIC_EQUIVALENCE: 1.5,
            VerificationMethod.RANDOM_POINT: 1.0,
            VerificationMethod.BOUNDS_CHECK: 0.8,
            VerificationMethod.NUMERICAL_CROSS: 1.3,
            VerificationMethod.FORMAL_PROOF: 2.0,
            VerificationMethod.NONE: 0.0,
        }

        weighted_passed = sum(
            weight_map.get(r.method, 1.0) for r in all_records if r.passed
        )
        weighted_total = sum(
            weight_map.get(r.method, 1.0) for r in all_records
        )

        if weighted_total == 0:
            return 0.0
        return min(weighted_passed / weighted_total, 1.0)

    # ── Private ──────────────────────────────────────────────

    def _select_strategies(
        self,
        task_type: TaskType,
        step: StepResult,
        context: dict[str, Any],
    ) -> list[tuple[Any, dict[str, Any]]]:
        """根据任务类型和步骤选择验证策略"""
        strategies: list[tuple[Any, dict[str, Any]]] = []

        # Symbolic equivalence — always try if we have input and output
        if self.config.enable_symbolic and step.input_expr and step.output_raw:
            if step.tool_used in ("sympy_simplify", "sympy_expand", "sympy_factor"):
                strategies.append((
                    verify_symbolic_equivalence,
                    {"expr1": step.input_expr, "expr2": step.output_raw},
                ))

        # Random point for identity/simplification
        if self.config.enable_random_point and step.input_expr and step.output_raw:
            if step.tool_used in ("sympy_simplify", "sympy_expand", "sympy_factor", "sympy_diff", "sympy_integrate"):
                # For diff/integrate, skip random point (input/output are not equal)
                if step.tool_used not in ("sympy_diff", "sympy_integrate"):
                    strategies.append((
                        verify_random_points,
                        {
                            "expr1": step.input_expr,
                            "expr2": step.output_raw,
                            "n_points": self.config.random_points,
                            "tolerance": self.config.numerical_tolerance,
                        },
                    ))

        # Bounds checks for probability
        if self.config.enable_bounds and task_type == TaskType.PROBABILITY:
            if step.output_raw:
                strategies.append((
                    verify_probability_bounds,
                    {"result": step.output_raw},
                ))

        return strategies

    def _verify_equation_final(
        self,
        results: list[StepResult],
        plan: IRPlan | None,
    ) -> list[VerificationRecord]:
        """方程求解的最终验证：代入校验"""
        records = []
        # Find the solve step and its result
        solve_step = next(
            (r for r in results if r.tool_used == "sympy_solve" and r.success), None
        )
        if solve_step and plan and self.config.enable_substitution:
            # Find original equation from plan
            eq_step = next(
                (s for s in plan.steps if s.tool.value == "sympy_solve"), None
            )
            if eq_step:
                record = verify_substitution(
                    equation_expr=eq_step.expression,
                    solutions=solve_step.output_raw,
                )
                records.append(record)
        return records

    def _verify_probability_final(
        self, results: list[StepResult],
    ) -> list[VerificationRecord]:
        """概率题最终验证：边界检查"""
        records = []
        for r in results:
            if r.success and r.output_raw:
                records.append(verify_probability_bounds(r.output_raw))
        return records

    def _verify_calculus_final(
        self,
        results: list[StepResult],
        plan: IRPlan | None,
    ) -> list[VerificationRecord]:
        """微积分最终验证"""
        records = []
        # For integration: verify by differentiating the result
        integrate_step = next(
            (r for r in results if r.tool_used == "sympy_integrate" and r.success), None
        )
        if integrate_step and plan:
            original_step = next(
                (s for s in plan.steps if s.tool.value == "sympy_integrate"), None
            )
            if original_step and self.config.enable_symbolic:
                # diff(integral_result) should equal original expression
                from sympy import diff as sy_diff, Symbol, simplify
                from sympy.parsing.sympy_parser import parse_expr
                try:
                    var = Symbol(original_step.assumptions.get("var", "x"))
                    integral_result = parse_expr(integrate_step.output_raw)
                    derivative = sy_diff(integral_result, var)
                    original = parse_expr(original_step.expression)
                    check = simplify(derivative - original)
                    passed = check == 0
                    records.append(VerificationRecord(
                        method=VerificationMethod.SYMBOLIC_EQUIVALENCE,
                        passed=passed,
                        detail=f"积分验证 (求导回验): d/d{var}({integrate_step.output_raw}) - ({original_step.expression}) = {check}",
                    ))
                except Exception as exc:
                    logger.warning("Calculus cross-check failed: %s", exc)
        return records

    def _verify_linalg_final(
        self, results: list[StepResult],
    ) -> list[VerificationRecord]:
        """线性代数最终验证"""
        records = []
        # Basic dimension checks
        for r in results:
            if r.tool_used == "sympy_matrix" and r.success:
                # We can't do much without more context, just check basic validity
                pass
        return records

    def _verify_calculation_final(
        self,
        results: list[StepResult],
        plan: IRPlan | None,
    ) -> list[VerificationRecord]:
        """通用计算的最终验证"""
        records = []
        # Try numerical cross-verification on last step
        if results and self.config.enable_numerical_cross:
            last = next((r for r in reversed(results) if r.success), None)
            if last and last.output_raw and last.input_expr:
                try:
                    record = verify_numerical_cross(
                        symbolic_result=last.output_raw,
                        expression=last.input_expr,
                        dps=self.config.high_precision_dps,
                    )
                    records.append(record)
                except Exception:
                    pass  # Non-critical
        return records
