"""
Planner — 规划器

输出结构化计划（分步目标、所需工具、停止条件）。
支持两种模式：
  1. LLM 生成计划
  2. 基于规则的快速计划（无 LLM 时的 fallback）

技能描述:
─────────────────────────────────────────────
名称: Planner (规划器)
角色: 数学问题的结构化解题规划
核心能力:
  1. LLM 规划        — 调用 LLM 生成多步 IRPlan (工具/表达式/依赖/精度)
  2. 规则规划 (6策略) — 方程/微积分/计算/概率/线代/默认 的规则模板
  3. 经验增强规划      — 整合知识库推荐策略到规划上下文
  4. 失败重规划        — 基于错误信息和失败步骤重新规划
  5. 工具感知          — 自动检测已注册工具，填入 Prompt
输入: MathTask (question, task_type, constraints)
输出: IRPlan (problem, task_type, variables, steps[], stop_condition)
规则策略详情:
  - equation_strategy: Solve → 代入验证
  - calculus_strategy: 根据关键词选 Integrate/Diff/Limit/Series
  - calculation_strategy: Simplify 通用化简
  - probability_strategy: Probability 计算 + 边界检查
  - linalg_strategy: Matrix 运算
  - default_strategy: SymPy Custom 自定义
交互方式:
  Orchestrator → plan(task) → IRPlan
  Orchestrator → replan(task, failed_steps, error) → IRPlan
─────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
from typing import Any

from math_agent.llm.client import LLMClient
from math_agent.llm.prompts import PLANNER_SYSTEM, PLANNER_USER
from math_agent.models.ir import IRPlan, IRStep, PrecisionType, ToolName
from math_agent.models.task import MathTask, TaskType
from math_agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class Planner:
    """
    规划器

    根据数学任务生成 IRPlan（结构化执行计划）。
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        registry: ToolRegistry | None = None,
    ):
        self.llm = llm_client
        self.registry = registry or ToolRegistry()

    def plan(self, task: MathTask) -> IRPlan:
        """生成执行计划"""
        # Try LLM planning first
        if self.llm:
            try:
                return self._llm_plan(task)
            except Exception as exc:
                logger.warning("LLM planning failed: %s, falling back to rule-based", exc)

        # Fallback: rule-based planning
        return self._rule_based_plan(task)

    def _llm_plan(self, task: MathTask) -> IRPlan:
        """使用 LLM 生成计划"""
        assert self.llm is not None

        tools_list = "\n".join(
            f"- {name}: {self.registry.get(name).description if self.registry.get(name) else ''}"
            for name in self.registry.list_tools()
        )

        result = self.llm.chat_structured(
            system_prompt=PLANNER_SYSTEM.format(tools_list=tools_list),
            user_prompt=PLANNER_USER.format(
                question=task.question,
                task_type=task.task_type.value,
                constraints=json.dumps(task.constraints, ensure_ascii=False),
                require_exact=task.require_exact,
            ),
        )

        # Parse into IRPlan
        steps = []
        for s in result.get("steps", []):
            try:
                tool_name = s.get("tool", "sympy_custom")
                # Validate tool name
                try:
                    tool = ToolName(tool_name)
                except ValueError:
                    tool = ToolName.SYMPY_CUSTOM

                precision_str = s.get("expected_precision", "exact")
                try:
                    precision = PrecisionType(precision_str)
                except ValueError:
                    precision = PrecisionType.EXACT

                steps.append(IRStep(
                    step_id=s.get("step_id", len(steps) + 1),
                    description=s.get("description", ""),
                    tool=tool,
                    expression=s.get("expression", ""),
                    assumptions=s.get("assumptions", {}),
                    depends_on=s.get("depends_on", []),
                    expected_precision=precision,
                ))
            except Exception as exc:
                logger.warning("Failed to parse step: %s — %s", s, exc)

        return IRPlan(
            problem=result.get("problem", task.question),
            task_type=result.get("task_type", task.task_type.value),
            variables=result.get("variables", {}),
            steps=steps,
            stop_condition=result.get("stop_condition", "所有步骤完成且验证通过"),
        )

    def _rule_based_plan(self, task: MathTask) -> IRPlan:
        """基于规则的计划生成（无 LLM fallback）"""
        strategy = _TASK_STRATEGIES.get(task.task_type, _default_strategy)
        return strategy(task)

    def replan(self, task: MathTask, failed_steps: list[int], error_info: str) -> IRPlan:
        """重新规划（验证失败后回溯）"""
        if self.llm:
            try:
                return self._llm_replan(task, failed_steps, error_info)
            except Exception as exc:
                logger.warning("LLM replanning failed: %s", exc)

        # Simple fallback: change strategy
        return self._rule_based_plan(task)

    def _llm_replan(self, task: MathTask, failed_steps: list[int], error_info: str) -> IRPlan:
        """使用 LLM 重新规划"""
        assert self.llm is not None

        tools_list = "\n".join(
            f"- {name}" for name in self.registry.list_tools()
        )

        extra_context = (
            f"\n\n## 注意：上一次尝试失败\n"
            f"失败步骤: {failed_steps}\n"
            f"错误信息: {error_info}\n"
            f"请换一种策略或调整参数重新规划。"
        )

        result = self.llm.chat_structured(
            system_prompt=PLANNER_SYSTEM.format(tools_list=tools_list) + extra_context,
            user_prompt=PLANNER_USER.format(
                question=task.question,
                task_type=task.task_type.value,
                constraints=json.dumps(task.constraints, ensure_ascii=False),
                require_exact=task.require_exact,
            ),
        )

        steps = []
        for s in result.get("steps", []):
            try:
                tool_name = s.get("tool", "sympy_custom")
                try:
                    tool = ToolName(tool_name)
                except ValueError:
                    tool = ToolName.SYMPY_CUSTOM

                steps.append(IRStep(
                    step_id=s.get("step_id", len(steps) + 1),
                    description=s.get("description", ""),
                    tool=tool,
                    expression=s.get("expression", ""),
                    assumptions=s.get("assumptions", {}),
                    depends_on=s.get("depends_on", []),
                    expected_precision=PrecisionType(s.get("expected_precision", "exact")),
                ))
            except Exception:
                pass

        return IRPlan(
            problem=result.get("problem", task.question),
            task_type=result.get("task_type", task.task_type.value),
            variables=result.get("variables", {}),
            steps=steps,
            stop_condition=result.get("stop_condition", "所有步骤完成且验证通过"),
        )


# ── Rule-based strategies ──────────────────────────────────────

def _equation_strategy(task: MathTask) -> IRPlan:
    """方程求解策略"""
    expr = task.question  # Will be refined by LLM, but basic fallback
    return IRPlan(
        problem=task.question,
        task_type=TaskType.EQUATION_SOLVING.value,
        variables={"x": "复数域"},
        steps=[
            IRStep(
                step_id=1,
                description="求解方程",
                tool=ToolName.SYMPY_SOLVE,
                expression=expr,
                assumptions={"var": "x"},
                expected_precision=PrecisionType.EXACT,
            ),
        ],
        stop_condition="求解完成且代入验证通过",
    )


def _calculus_strategy(task: MathTask) -> IRPlan:
    """微积分策略"""
    q = task.question.lower()
    if "积分" in q or "integral" in q or "integrate" in q:
        tool = ToolName.SYMPY_INTEGRATE
        desc = "计算积分"
    elif "导数" in q or "微分" in q or "diff" in q or "derivative" in q:
        tool = ToolName.SYMPY_DIFF
        desc = "求导"
    elif "极限" in q or "limit" in q:
        tool = ToolName.SYMPY_LIMIT
        desc = "求极限"
    elif "级数" in q or "series" in q:
        tool = ToolName.SYMPY_SERIES
        desc = "级数展开"
    else:
        tool = ToolName.SYMPY_CUSTOM
        desc = "微积分计算"

    return IRPlan(
        problem=task.question,
        task_type=TaskType.CALCULUS.value,
        variables={"x": "实数"},
        steps=[
            IRStep(
                step_id=1,
                description=desc,
                tool=tool,
                expression=task.question,
                assumptions={"var": "x"},
                expected_precision=PrecisionType.EXACT,
            ),
        ],
        stop_condition="计算完成且验证通过",
    )


def _calculation_strategy(task: MathTask) -> IRPlan:
    """通用计算策略"""
    return IRPlan(
        problem=task.question,
        task_type=TaskType.CALCULATION.value,
        variables={},
        steps=[
            IRStep(
                step_id=1,
                description="化简/计算表达式",
                tool=ToolName.SYMPY_SIMPLIFY,
                expression=task.question,
                assumptions={},
                expected_precision=PrecisionType.EXACT,
            ),
        ],
        stop_condition="计算完成",
    )


def _probability_strategy(task: MathTask) -> IRPlan:
    """概率统计策略"""
    return IRPlan(
        problem=task.question,
        task_type=TaskType.PROBABILITY.value,
        variables={},
        steps=[
            IRStep(
                step_id=1,
                description="概率计算",
                tool=ToolName.SYMPY_PROBABILITY,
                expression=task.question,
                assumptions={},
                expected_precision=PrecisionType.EXACT,
            ),
        ],
        stop_condition="计算完成且边界检查通过",
    )


def _linalg_strategy(task: MathTask) -> IRPlan:
    """线性代数策略"""
    return IRPlan(
        problem=task.question,
        task_type=TaskType.LINEAR_ALGEBRA.value,
        variables={},
        steps=[
            IRStep(
                step_id=1,
                description="矩阵运算",
                tool=ToolName.SYMPY_MATRIX,
                expression=task.question,
                assumptions={"operation": "det"},
                expected_precision=PrecisionType.EXACT,
            ),
        ],
        stop_condition="计算完成",
    )


def _default_strategy(task: MathTask) -> IRPlan:
    """默认策略：使用自定义 SymPy"""
    return IRPlan(
        problem=task.question,
        task_type=task.task_type.value,
        variables={},
        steps=[
            IRStep(
                step_id=1,
                description="执行数学运算",
                tool=ToolName.SYMPY_CUSTOM,
                expression=task.question,
                assumptions={},
                expected_precision=PrecisionType.EXACT,
            ),
        ],
        stop_condition="计算完成",
    )


_TASK_STRATEGIES = {
    TaskType.EQUATION_SOLVING: _equation_strategy,
    TaskType.CALCULUS: _calculus_strategy,
    TaskType.CALCULATION: _calculation_strategy,
    TaskType.PROBABILITY: _probability_strategy,
    TaskType.LINEAR_ALGEBRA: _linalg_strategy,
}
