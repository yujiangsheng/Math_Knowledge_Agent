"""
主编排器 (Orchestrator) — Math Knowledge Agent 的核心控制器

将 Router → Planner → Executor → Verifier → Critic 串联成
可回滚的多步工作流，集成知识库与 RAG 检索。

核心原则:
    LLM 不直接"相信自己算的"，只做"调度 + 解释"；
    正确性来自外部可验证工具。

工作流:
    0. 知识检索 (Knowledge Retrieval) — 本地知识库 + Web 搜索回退
    1. 题型路由 (Router) — 自动识别问题类型
    2. 生成计划 (Planner) — 构建结构化执行计划 (IRPlan)
    3. 工具执行 (Executor) — 依次调用 CAS/数值/Lean 工具
    4. 多策略验证 (Verifier) — 代入/符号等价/随机点/边界/数值交叉
    5. 质量审查 (Critic) — 发现问题则回溯重试
    6. 自然语言解释 (Explainer) — LLM 生成人类可读解释
    7. 知识存储 (Knowledge Store) — 将已验证结果存入知识库

特殊模式:
    - 理论推导模式: 对 PROOF 类型问题，直接调用 LLM 生成推导过程
    - 纯规则模式: 无 LLM 时使用内置规则策略

组件交互:
    TaskRouter → 题型分类
    KnowledgeRetriever → 检索历史知识 + 策略推荐
    WebSearchFallback → 搜索互联网 (回退)
    Planner → 生成 IRPlan (注入知识上下文)
    ToolExecutor → 执行工具调用
    Verifier → 多策略验证
    Critic → 质量审查与回溯
    KnowledgeStore → 存储新知识
    ExperienceManager → 记录策略经验
"""

from __future__ import annotations

import logging
import time
from typing import Any

from math_agent.agents.critic import Critic
from math_agent.agents.planner import Planner
from math_agent.agents.router import TaskRouter
from math_agent.knowledge.store import KnowledgeStore
from math_agent.knowledge.experience import ExperienceManager
from math_agent.rag.retriever import KnowledgeRetriever
from math_agent.rag.web_search import WebSearchFallback
from math_agent.llm.client import LLMClient
from math_agent.llm.prompts import EXPLAINER_SYSTEM, EXPLAINER_USER, DERIVATION_SYSTEM, DERIVATION_USER
from math_agent.models.ir import IRPlan
from math_agent.models.result import (
    FinalResult,
    PrecisionType,
    StepResult,
    VerificationMethod,
    VerificationRecord,
)
from math_agent.models.task import MathTask, TaskType
from math_agent.tools.executor import ToolExecutor
from math_agent.verifier.verifier import Verifier, VerificationConfig

logger = logging.getLogger(__name__)


class OrchestratorConfig:
    """
    编排器配置 — 控制整个工作流的行为参数

    属性:
        max_retries: 验证失败后的最大重试次数（Critic 触发回溯）
        max_steps: 单次解题的最大步骤数（防止无限循环）
        tool_timeout: 单步工具执行超时时间（秒）
        show_verification: 是否在输出中显示验证报告
        show_steps: 是否在输出中显示中间步骤
        language: 输出语言（"zh" = 中文, "en" = 英文）
        enable_knowledge: 是否启用知识库（持久化 + 检索）
        enable_web_search: 是否启用 Web 搜索回退
        kb_dir: 知识库存储目录（None = 默认 ~/.math_agent/knowledge/）
        experience_dir: 经验库目录（None = 默认 ~/.math_agent/experience/）
    """

    def __init__(
        self,
        max_retries: int = 3,
        max_steps: int = 20,
        tool_timeout: float = 30.0,
        show_verification: bool = True,
        show_steps: bool = True,
        language: str = "zh",
        enable_knowledge: bool = True,
        enable_web_search: bool = True,
        kb_dir: str | None = None,
        experience_dir: str | None = None,
    ):
        self.max_retries = max_retries
        self.max_steps = max_steps
        self.tool_timeout = tool_timeout
        self.show_verification = show_verification
        self.show_steps = show_steps
        self.language = language
        self.enable_knowledge = enable_knowledge
        self.enable_web_search = enable_web_search
        self.kb_dir = kb_dir
        self.experience_dir = experience_dir


class Orchestrator:
    """
    主编排器 — Math Knowledge Agent 的核心

    工作流 (增强版):
    0. [知识检索] 检索本地知识库 + 经验推荐
    1. Router 识别题型
    2. Planner 生成结构化执行计划 (IRPlan)，注入知识上下文
    3. Executor 执行每步工具调用
    4. Verifier 验证每步 + 最终结果
    5. Critic 审查，若失败则回溯重试
    6. 生成最终答案 + 验证报告
    7. [知识存储] 存入已验证结果、记录策略经验
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        config: OrchestratorConfig | None = None,
        verifier_config: VerificationConfig | None = None,
    ):
        self.llm = llm_client
        self.config = config or OrchestratorConfig()
        self.router = TaskRouter(llm_client)
        self.planner = Planner(llm_client)
        self.executor = ToolExecutor(timeout=self.config.tool_timeout)
        self.verifier = Verifier(verifier_config)
        self.critic = Critic(llm_client)

        # Knowledge & Experience subsystem
        if self.config.enable_knowledge:
            self.knowledge_store = KnowledgeStore(self.config.kb_dir)
            self.experience_mgr = ExperienceManager(self.config.experience_dir)
            self.retriever = KnowledgeRetriever(
                self.knowledge_store, self.experience_mgr,
            )
        else:
            self.knowledge_store = None
            self.experience_mgr = None
            self.retriever = None

        # Web search fallback
        if self.config.enable_web_search:
            self.web_search = WebSearchFallback()
        else:
            self.web_search = None

    def solve(self, question: str, **kwargs: Any) -> FinalResult:
        """
        解决数学问题 — 完整工作流 (知识增强版)

        Args:
            question: 用户的数学问题
            **kwargs: 额外参数（constraints, require_exact 等）

        Returns:
            FinalResult — 包含答案、验证报告、置信度
        """
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("开始解题: %s", question[:100])
        logger.info("=" * 60)

        # ── Step 0: Knowledge Retrieval ──
        knowledge_context = ""
        web_context = ""
        retrieval_result = None

        if self.retriever:
            # 先做一次快速路由来获取题型
            quick_type = self.router.classify(question)
            retrieval_result = self.retriever.retrieve_context(
                question, quick_type.value,
            )
            if retrieval_result.context_text:
                knowledge_context = retrieval_result.context_text
                logger.info(
                    "知识检索: 找到 %d 条相关知识, 充足=%s, 置信度=%.2f",
                    len(retrieval_result.knowledge_entries),
                    retrieval_result.is_sufficient,
                    retrieval_result.confidence_score,
                )

            # 如果本地知识不足，尝试 Web 搜索
            if not retrieval_result.is_sufficient and self.web_search:
                logger.info("本地知识不足，尝试 Web 搜索...")
                web_result = self.web_search.search(question, quick_type.value)
                if web_result.results:
                    web_context = web_result.context_text
                    logger.info("Web 搜索: 找到 %d 条结果", len(web_result.results))

        # ── Step 1: Route ──
        task = self.router.route(question, **kwargs)
        logger.info("题型识别: %s", task.task_type.value)

        # Inject knowledge context into task constraints
        if knowledge_context or web_context:
            task.constraints["_knowledge_context"] = knowledge_context
            task.constraints["_web_context"] = web_context

        # ── 理论推导模式: proof / derivation 类问题直接用 LLM ──
        if task.task_type == TaskType.PROOF and self.llm:
            logger.info("检测到理论推导类问题，使用 LLM 直接推导模式")
            return self._solve_derivation(
                question, task, knowledge_context, web_context, start_time,
            )

        # ── Step 2-5: Plan → Execute → Verify → Critique (with retry) ──
        retries = 0
        best_result: FinalResult | None = None
        tool_sequence_used: list[str] = []
        verification_methods_used: list[str] = []

        while retries <= self.config.max_retries:
            if retries > 0:
                logger.info("─── 第 %d 次重试 ───", retries)

            # Plan
            if retries == 0:
                plan = self.planner.plan(task)
            else:
                # Replan with error context
                failed_steps = [
                    r.step_id for r in (best_result.steps if best_result else [])
                    if not r.success
                ]
                error_info = (
                    best_result.verification_report() if best_result else "未知错误"
                )
                plan = self.planner.replan(task, failed_steps, error_info)

            logger.info("执行计划:\n%s", plan.to_prompt_str())

            # Execute
            step_results = self.executor.execute_plan(plan.steps)

            # Track tools used
            tool_sequence_used = [sr.tool_used for sr in step_results if sr.success]

            # Verify each step
            all_step_verifications: list[VerificationRecord] = []
            for sr in step_results:
                if sr.success:
                    v_records = self.verifier.verify_step(
                        sr, task.task_type, plan
                    )
                    sr.verification = v_records
                    all_step_verifications.extend(v_records)

            # Final verification
            final_verifications = self.verifier.verify_final(
                step_results, task.task_type, plan
            )
            all_verifications = all_step_verifications + final_verifications

            # Track verification methods
            verification_methods_used = list(set(
                v.method.value for v in all_verifications
            ))

            # Compute confidence
            confidence = self.verifier.compute_confidence(
                all_step_verifications, final_verifications
            )

            # Build result
            last_success = next(
                (r for r in reversed(step_results) if r.success), None
            )
            answer = last_success.output_raw if last_success else "无法求解"
            answer_latex = last_success.output_latex if last_success else ""
            precision = last_success.precision if last_success else PrecisionType.EXACT

            result = FinalResult(
                problem=question,
                answer=answer,
                answer_latex=answer_latex,
                precision=precision,
                confidence=confidence,
                steps=step_results,
                verification_summary=all_verifications,
                retries_used=retries,
            )

            # Critic review
            critic_result = self.critic.review(plan, step_results, all_verifications)

            if not critic_result.needs_revision:
                logger.info("Critic 审查通过 ✓")
                best_result = result
                break
            else:
                logger.warning(
                    "Critic 发现问题: %s — 建议: %s",
                    critic_result.issues, critic_result.suggestion,
                )
                best_result = result
                retries += 1

        if best_result is None:
            best_result = FinalResult(
                problem=question,
                answer="求解失败",
                precision=PrecisionType.EXACT,
                confidence=0.0,
            )

        # ── Step 6: Generate explanation ──
        best_result.explanation = self._generate_explanation(
            best_result, task, plan
        )

        elapsed = time.time() - start_time

        # ── Step 7: Knowledge Storage & Experience Recording ──
        self._store_knowledge(best_result, task, plan, tool_sequence_used)
        self._record_experience(
            task, tool_sequence_used, verification_methods_used,
            best_result, elapsed,
        )

        logger.info(
            "解题完成 (%.2fs, 重试 %d 次, 置信度 %.0f%%)",
            elapsed, best_result.retries_used, best_result.confidence * 100,
        )

        return best_result

    def _solve_derivation(
        self,
        question: str,
        task: MathTask,
        knowledge_context: str,
        web_context: str,
        start_time: float,
    ) -> FinalResult:
        """
        理论推导模式 — 直接用 LLM 生成完整推导

        适用于证明、算法推导等不需要 CAS 计算的理论问题。
        LLM 直接生成结构化推导，跳过 Plan → Tool → Verify 管线。
        """
        assert self.llm is not None

        # Build knowledge context for prompt
        ctx_parts = []
        if knowledge_context:
            ctx_parts.append(f"**已知相关知识**:\n{knowledge_context}")
        if web_context:
            ctx_parts.append(f"**参考资料**:\n{web_context}")
        ctx_str = "\n\n".join(ctx_parts)

        # Call LLM for derivation
        logger.info("调用 LLM 生成理论推导...")
        derivation = self.llm.chat(
            messages=[
                {"role": "system", "content": DERIVATION_SYSTEM},
                {"role": "user", "content": DERIVATION_USER.format(
                    question=question,
                    knowledge_context=ctx_str,
                )},
            ],
            max_tokens=8192,
        )

        logger.info("LLM 推导完成 (%d 字符)", len(derivation))

        # Build a synthetic step result for the derivation
        step = StepResult(
            step_id=1,
            tool_used="llm_derivation",
            input_expr=question,
            output_raw=f"LLM 直接推导完成 ({len(derivation)} 字符)，详见解答说明",
            output_latex="",
            precision=PrecisionType.EXACT,
        )

        # Build a simple verification record
        verifications = [
            VerificationRecord(
                method=VerificationMethod.NONE,
                passed=True,
                detail="理论推导由 LLM 直接生成，需人工审阅验证",
            )
        ]

        # Confidence: LLM derivation without CAS verification gets moderate confidence
        confidence = 0.65

        result = FinalResult(
            problem=question,
            answer="详见推导过程",
            answer_latex="",
            precision=PrecisionType.EXACT,
            confidence=confidence,
            steps=[step],
            verification_summary=verifications,
            retries_used=0,
            explanation=derivation,
        )

        elapsed = time.time() - start_time

        # Store knowledge & record experience
        plan = IRPlan(
            problem=question,
            task_type=task.task_type.value,
            variables={},
            steps=[],
            stop_condition="LLM 推导完成",
        )
        self._store_knowledge(result, task, plan, ["llm_derivation"])
        self._record_experience(
            task, ["llm_derivation"], ["none"], result, elapsed,
        )

        logger.info(
            "推导完成 (%.2fs, 置信度 %.0f%%)", elapsed, confidence * 100,
        )

        return result

    def _store_knowledge(
        self,
        result: FinalResult,
        task: MathTask,
        plan: IRPlan,
        tool_sequence: list[str],
    ) -> None:
        """存储已验证的知识"""
        if not self.knowledge_store:
            return
        if result.confidence < 0.3:
            logger.debug("置信度过低 (%.2f)，跳过知识存储", result.confidence)
            return

        try:
            self.knowledge_store.save(
                question=result.problem,
                task_type=task.task_type.value,
                plan_json=plan.model_dump(),
                steps_json=[s.model_dump() for s in result.steps],
                answer=result.answer,
                confidence=result.confidence,
                answer_latex=result.answer_latex,
                precision=result.precision.value,
                verification_summary=[
                    v.model_dump() for v in result.verification_summary
                ],
                strategy_used=",".join(tool_sequence),
                source="self",
            )
        except Exception as exc:
            logger.warning("知识存储失败: %s", exc)

    def _record_experience(
        self,
        task: MathTask,
        tool_sequence: list[str],
        verification_methods: list[str],
        result: FinalResult,
        duration: float,
    ) -> None:
        """记录策略经验"""
        if not self.experience_mgr:
            return

        success = result.confidence >= 0.5 and result.answer != "求解失败"
        failure_reason = ""
        if not success:
            # Collect failure reasons
            failures = [s.error for s in result.steps if s.error]
            v_failures = [
                v.detail for v in result.verification_summary if not v.passed
            ]
            failure_reason = "; ".join(failures + v_failures)[:200]

        try:
            self.experience_mgr.record_outcome(
                task_type=task.task_type.value,
                tool_sequence=tool_sequence,
                verification_methods=verification_methods,
                success=success,
                confidence=result.confidence,
                retries=result.retries_used,
                failure_reason=failure_reason,
                duration=duration,
            )
        except Exception as exc:
            logger.warning("经验记录失败: %s", exc)

    def _generate_explanation(
        self,
        result: FinalResult,
        task: MathTask,
        plan: IRPlan,
    ) -> str:
        """生成自然语言解答"""
        # Build steps detail
        steps_detail = []
        for sr in result.steps:
            status = "✓" if sr.success else "✗"
            steps_detail.append(
                f"Step {sr.step_id} [{sr.tool_used}] {status}\n"
                f"  输入: {sr.input_expr}\n"
                f"  输出: {sr.output_raw}\n"
                f"  精度: {sr.precision.value}"
            )
            if sr.verification:
                for v in sr.verification:
                    steps_detail.append(
                        f"  验证 [{v.method.value}]: {'✓' if v.passed else '✗'} {v.detail[:80]}"
                    )

        steps_str = "\n".join(steps_detail)
        verification_report = result.verification_report()

        # Try LLM explanation
        if self.llm:
            try:
                explanation = self.llm.chat(
                    messages=[
                        {"role": "system", "content": EXPLAINER_SYSTEM},
                        {"role": "user", "content": EXPLAINER_USER.format(
                            problem=result.problem,
                            task_type=task.task_type.value,
                            steps_detail=steps_str,
                            verification_report=verification_report,
                            final_answer=result.answer,
                            precision=result.precision.value,
                        )},
                    ],
                )
                return explanation
            except Exception as exc:
                logger.warning("LLM explanation failed: %s", exc)

        # Fallback: structured plain text
        lines = [
            f"## 解答",
            f"**题目**: {result.problem}",
            f"",
            f"### 求解过程",
            steps_str,
            f"",
            f"### 最终答案",
            f"$$  {result.answer_latex or result.answer}  $$",
            f"",
            f"**精度**: {result.precision.value}",
            f"",
            verification_report,
        ]
        return "\n".join(lines)
