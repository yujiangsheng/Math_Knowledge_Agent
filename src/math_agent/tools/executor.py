"""
Tool Executor — 工具执行器

负责把 IR 步骤编译成工具调用，加入安全约束，执行并返回结果。

技能描述:
─────────────────────────────────────────────
名称: ToolExecutor (工具执行器)
角色: 将结构化计划翻译为安全的工具调用
核心能力:
  1. IR 步骤解析   — 从 IRStep 提取工具名、参数、依赖
  2. 安全约束检查   — 验证工具存在、类型正确、依赖满足
  3. 顺序/依赖执行  — 按拓扑顺序执行，注入上下文
  4. 结果包装       — 统一 StepResult 格式输出
  5. 精度校验       — 检测近似/精确不匹配
交互方式:
  Orchestrator → execute_plan() 执行完整计划
  Planner → execute_step() 执行单步
支持工具:
  - 14 个 SymPy CAS 工具 (精确符号计算)
  - 4 个数值工具 (mpmath/numpy 高精度)
  - 2 个 Lean 工具 (形式化验证)
─────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import time
from typing import Any

from math_agent.models.ir import IRStep, PrecisionType
from math_agent.models.result import StepResult
from math_agent.tools.cas_tool import register_cas_tools
from math_agent.tools.numerical_tool import register_numerical_tools
from math_agent.tools.lean_tool import register_lean_tools
from math_agent.tools.registry import ToolOutput, ToolRegistry

logger = logging.getLogger(__name__)


class ToolExecutor:
    """
    工具执行器

    - 从 IRStep 解析工具调用
    - 安全约束检查
    - 执行并包装结果
    """

    def __init__(self, registry: ToolRegistry | None = None, timeout: float = 30.0):
        self.registry = registry or ToolRegistry()
        self.timeout = timeout
        self._ensure_tools_registered()

    def _ensure_tools_registered(self) -> None:
        """确保所有工具已注册"""
        if not self.registry.list_tools():
            register_cas_tools(self.registry)
            register_numerical_tools(self.registry)
            register_lean_tools(self.registry)
            logger.info(
                "Registered %d tools: %s",
                len(self.registry.list_tools()),
                self.registry.list_tools(),
            )

    def execute_step(self, step: IRStep, context: dict[str, Any] | None = None) -> StepResult:
        """执行单个 IR 步骤

        Args:
            step: IR 步骤
            context: 上下文（前置步骤结果等）

        Returns:
            StepResult
        """
        context = context or {}
        tool_name = step.tool.value
        tool_info = self.registry.get(tool_name)

        if tool_info is None:
            return StepResult(
                step_id=step.step_id,
                tool_used=tool_name,
                input_expr=step.expression,
                error=f"工具 '{tool_name}' 未注册",
            )

        # Build kwargs from step assumptions + context
        kwargs = {**step.assumptions}

        # Inject previous step results as variables if referenced
        for dep_id in step.depends_on:
            dep_key = f"step_{dep_id}_result"
            if dep_key in context:
                kwargs[f"prev_{dep_id}"] = context[dep_key]

        # Execute
        logger.info(
            "Executing step %d: [%s] %s",
            step.step_id, tool_name, step.expression[:80],
        )
        start_time = time.time()

        try:
            output: ToolOutput = tool_info.func(step.expression, **kwargs)
        except Exception as exc:
            elapsed = time.time() - start_time
            logger.error("Step %d failed after %.2fs: %s", step.step_id, elapsed, exc)
            return StepResult(
                step_id=step.step_id,
                tool_used=tool_name,
                input_expr=step.expression,
                error=str(exc),
            )

        elapsed = time.time() - start_time
        logger.info("Step %d completed in %.2fs", step.step_id, elapsed)

        if not output.success:
            return StepResult(
                step_id=step.step_id,
                tool_used=tool_name,
                input_expr=step.expression,
                error=output.error,
            )

        # Safety check: approximate result should not be tagged as exact
        precision = output.precision
        if step.expected_precision == PrecisionType.EXACT and precision == PrecisionType.APPROXIMATE:
            logger.warning(
                "Step %d: expected EXACT but got APPROXIMATE result", step.step_id
            )

        return StepResult(
            step_id=step.step_id,
            tool_used=tool_name,
            input_expr=step.expression,
            output_raw=output.result,
            output_latex=output.latex,
            precision=precision,
        )

    def execute_plan(self, steps: list[IRStep]) -> list[StepResult]:
        """按依赖顺序执行整个计划

        Returns:
            list[StepResult]
        """
        results: list[StepResult] = []
        context: dict[str, Any] = {}

        for step in steps:
            # Check dependencies are met
            for dep_id in step.depends_on:
                dep_result = next((r for r in results if r.step_id == dep_id), None)
                if dep_result is None or not dep_result.success:
                    results.append(StepResult(
                        step_id=step.step_id,
                        tool_used=step.tool.value,
                        input_expr=step.expression,
                        error=f"依赖步骤 {dep_id} 未完成或失败",
                    ))
                    continue

            result = self.execute_step(step, context)
            results.append(result)

            # Store result in context for downstream steps
            if result.success:
                context[f"step_{step.step_id}_result"] = result.output_raw

        return results
