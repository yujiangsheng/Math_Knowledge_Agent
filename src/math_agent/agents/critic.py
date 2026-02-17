"""
Critic / Refiner — 自检与改写

若验证失败：自动回溯到上一步，换策略或换工具。
这就是 Agentic 的优势：失败可恢复，而不是"一次性生成就结束"。

技能描述:
─────────────────────────────────────────────
名称: Critic (审查器 / 改写器)
角色: 解题结果的质量审查与回溯决策
核心能力:
  1. 规则审查 (4项):
     a. 步骤失败检测 — 任何 step 执行失败则标记
     b. 验证失败检测 — 任何 verification 不通过则标记
     c. 精度不匹配   — 期望精确但得到近似值
     d. 空结果检测   — 步骤有输出但为空字符串
  2. LLM 深度审查   — 分析是否遗漏解/引入伪解/域约束不当
  3. 回溯建议       — 推荐换策略、调整参数或增加验证
  4. 步骤修订       — 生成修改后的 IRStep 列表
输入: (IRPlan, list[StepResult], list[VerificationRecord])
输出: CriticResult (needs_revision, issues[], suggestion, revised_steps)
交互方式:
  Orchestrator → review() → CriticResult
  若 needs_revision=True → Orchestrator 触发 Planner.replan()
─────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
from typing import Any

from math_agent.llm.client import LLMClient
from math_agent.llm.prompts import CRITIC_SYSTEM, CRITIC_USER
from math_agent.models.ir import IRPlan, IRStep, PrecisionType, ToolName
from math_agent.models.result import FinalResult, StepResult, VerificationRecord

logger = logging.getLogger(__name__)


class CriticResult:
    """Critic 审查结果"""

    def __init__(
        self,
        needs_revision: bool = False,
        issues: list[str] | None = None,
        suggestion: str = "",
        revised_steps: list[IRStep] | None = None,
    ):
        self.needs_revision = needs_revision
        self.issues = issues or []
        self.suggestion = suggestion
        self.revised_steps = revised_steps

    def __repr__(self) -> str:
        if not self.needs_revision:
            return "CriticResult(OK)"
        return f"CriticResult(needs_revision=True, issues={self.issues})"


class Critic:
    """
    Critic / Refiner

    分析执行结果和验证报告，决定是否需要回溯修正。
    """

    def __init__(self, llm_client: LLMClient | None = None):
        self.llm = llm_client

    def review(
        self,
        plan: IRPlan,
        results: list[StepResult],
        verification: list[VerificationRecord],
    ) -> CriticResult:
        """审查执行结果"""
        # 1. Rule-based checks first
        rule_result = self._rule_based_review(plan, results, verification)
        if rule_result.needs_revision:
            return rule_result

        # 2. LLM review for deeper analysis
        if self.llm:
            try:
                return self._llm_review(plan, results, verification)
            except Exception as exc:
                logger.warning("LLM critic failed: %s", exc)

        return CriticResult(needs_revision=False)

    def _rule_based_review(
        self,
        plan: IRPlan,
        results: list[StepResult],
        verification: list[VerificationRecord],
    ) -> CriticResult:
        """基于规则的审查"""
        issues: list[str] = []

        # Check 1: Any step failures?
        failed = [r for r in results if not r.success]
        if failed:
            issues.append(f"{len(failed)} 步执行失败: {[r.step_id for r in failed]}")

        # Check 2: Any verification failures?
        v_failed = [v for v in verification if not v.passed]
        if v_failed:
            issues.append(f"{len(v_failed)} 项验证失败: {[v.method.value for v in v_failed]}")

        # Check 3: Precision mismatch
        for r in results:
            if r.success and r.precision == PrecisionType.APPROXIMATE:
                # Find corresponding plan step
                plan_step = next(
                    (s for s in plan.steps if s.step_id == r.step_id), None
                )
                if plan_step and plan_step.expected_precision == PrecisionType.EXACT:
                    issues.append(
                        f"步骤 {r.step_id}: 期望精确结果但得到近似值"
                    )

        # Check 4: Empty results
        empty = [r for r in results if r.success and not r.output_raw.strip()]
        if empty:
            issues.append(f"步骤 {[r.step_id for r in empty]} 输出为空")

        if issues:
            return CriticResult(
                needs_revision=True,
                issues=issues,
                suggestion="建议换策略或调整参数重试",
            )

        return CriticResult(needs_revision=False)

    def _llm_review(
        self,
        plan: IRPlan,
        results: list[StepResult],
        verification: list[VerificationRecord],
    ) -> CriticResult:
        """使用 LLM 深度审查"""
        assert self.llm is not None

        # Serialize for LLM
        results_str = "\n".join(
            f"  Step {r.step_id} [{r.tool_used}]: "
            f"{'✓' if r.success else '✗'} "
            f"输入={r.input_expr[:60]}, 输出={r.output_raw[:60]}"
            for r in results
        )
        verification_str = "\n".join(
            f"  [{v.method.value}] {'✓' if v.passed else '✗'}: {v.detail[:80]}"
            for v in verification
        )

        response = self.llm.chat_structured(
            system_prompt=CRITIC_SYSTEM,
            user_prompt=CRITIC_USER.format(
                problem=plan.problem,
                plan=plan.to_prompt_str(),
                results=results_str,
                verification=verification_str,
            ),
        )

        needs_revision = response.get("needs_revision", False)
        issues = response.get("issues", [])
        suggestion = response.get("suggestion", "")
        revised_steps = None

        if needs_revision and "revised_steps" in response:
            revised_steps = []
            for s in response["revised_steps"]:
                try:
                    tool_name = s.get("tool", "sympy_custom")
                    try:
                        tool = ToolName(tool_name)
                    except ValueError:
                        tool = ToolName.SYMPY_CUSTOM

                    revised_steps.append(IRStep(
                        step_id=s.get("step_id", len(revised_steps) + 1),
                        description=s.get("description", ""),
                        tool=tool,
                        expression=s.get("expression", ""),
                        assumptions=s.get("assumptions", {}),
                        depends_on=s.get("depends_on", []),
                        expected_precision=PrecisionType(s.get("expected_precision", "exact")),
                    ))
                except Exception:
                    pass

        return CriticResult(
            needs_revision=needs_revision,
            issues=issues,
            suggestion=suggestion,
            revised_steps=revised_steps or None,
        )
