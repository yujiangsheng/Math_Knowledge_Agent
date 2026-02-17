"""
Task Router — 题型路由器

分类器决定走 CAS 还是数值路线，以及选择验证策略组合。

技能描述:
─────────────────────────────────────────────
名称: TaskRouter (题型路由器)
角色: 数学问题的first-pass分类与路由
核心能力:
  1. 关键词快速分类  — 基于 60+ 中英文数学关键词，毫秒级分类
  2. 优先级权重       — 专用题型(积分/方程)权重=3，通用题型(计算)权重=1
                        避免"计算 ∫ sin(x) dx"被误分为 calculation
  3. LLM 深度分类    — 关键词不够时，调用 LLM 做语义分类
  4. 任务构建         — 生成 MathTask 对象，携带约束条件
输入: 自然语言数学问题 (中文/英文)
输出: MathTask (question, task_type, constraints, require_exact)
支持题型 (9 类):
  - calculation: 数值计算、表达式化简、因式分解
  - equation_solving: 方程/方程组求解
  - proof: 数学证明、恒等式证明
  - combinatorics: 排列组合、计数
  - probability: 概率与统计
  - calculus: 微积分 (导数/积分/极限/级数)
  - linear_algebra: 线性代数 (矩阵/特征值/行列式)
  - number_theory: 数论 (素数/模/整除)
  - general: 其他数学问题
交互方式:
  Orchestrator → route(question) → MathTask
─────────────────────────────────────────────
"""

from __future__ import annotations

import logging
from typing import Any

from math_agent.llm.client import LLMClient
from math_agent.llm.prompts import ROUTER_SYSTEM, ROUTER_USER
from math_agent.models.task import MathTask, TaskType

logger = logging.getLogger(__name__)

# Keyword-based fast classification (fallback when LLM unavailable)
_KEYWORD_MAP: dict[str, TaskType] = {
    "求解": TaskType.EQUATION_SOLVING,
    "solve": TaskType.EQUATION_SOLVING,
    "方程": TaskType.EQUATION_SOLVING,
    "equation": TaskType.EQUATION_SOLVING,
    "证明": TaskType.PROOF,
    "prove": TaskType.PROOF,
    "proof": TaskType.PROOF,
    "推导": TaskType.PROOF,
    "derivation": TaskType.PROOF,
    "derive": TaskType.PROOF,
    "反向传播": TaskType.PROOF,
    "backpropagation": TaskType.PROOF,
    "backprop": TaskType.PROOF,
    "概率": TaskType.PROBABILITY,
    "probability": TaskType.PROBABILITY,
    "期望": TaskType.PROBABILITY,
    "方差": TaskType.PROBABILITY,
    "积分": TaskType.CALCULUS,
    "integral": TaskType.CALCULUS,
    "integrate": TaskType.CALCULUS,
    "微分": TaskType.CALCULUS,
    "导数": TaskType.CALCULUS,
    "derivative": TaskType.CALCULUS,
    "极限": TaskType.CALCULUS,
    "limit": TaskType.CALCULUS,
    "级数": TaskType.CALCULUS,
    "series": TaskType.CALCULUS,
    "矩阵": TaskType.LINEAR_ALGEBRA,
    "matrix": TaskType.LINEAR_ALGEBRA,
    "行列式": TaskType.LINEAR_ALGEBRA,
    "determinant": TaskType.LINEAR_ALGEBRA,
    "特征值": TaskType.LINEAR_ALGEBRA,
    "eigenvalue": TaskType.LINEAR_ALGEBRA,
    "排列": TaskType.COMBINATORICS,
    "组合": TaskType.COMBINATORICS,
    "combination": TaskType.COMBINATORICS,
    "permutation": TaskType.COMBINATORICS,
    "化简": TaskType.CALCULATION,
    "simplify": TaskType.CALCULATION,
    "计算": TaskType.CALCULATION,
    "calculate": TaskType.CALCULATION,
    "因式分解": TaskType.CALCULATION,
    "factor": TaskType.CALCULATION,
    "素数": TaskType.NUMBER_THEORY,
    "prime": TaskType.NUMBER_THEORY,
    "整除": TaskType.NUMBER_THEORY,
    "模": TaskType.NUMBER_THEORY,
    "mod": TaskType.NUMBER_THEORY,
}


class TaskRouter:
    """
    题型路由器

    先尝试关键词快速分类，如不确定则调用 LLM。
    """

    def __init__(self, llm_client: LLMClient | None = None):
        self.llm = llm_client

    def classify(self, question: str) -> TaskType:
        """分类数学问题"""
        # 1. Quick keyword match
        result = self._keyword_classify(question)
        if result != TaskType.GENERAL:
            logger.info("Keyword classification: %s", result.value)
            return result

        # 2. LLM classification
        if self.llm:
            try:
                result = self._llm_classify(question)
                logger.info("LLM classification: %s", result.value)
                return result
            except Exception as exc:
                logger.warning("LLM classification failed: %s, falling back to GENERAL", exc)

        return TaskType.GENERAL

    def route(self, question: str, **kwargs: Any) -> MathTask:
        """分类并创建 MathTask"""
        task_type = self.classify(question)
        return MathTask(
            question=question,
            task_type=task_type,
            constraints=kwargs.get("constraints", {}),
            require_exact=kwargs.get("require_exact", True),
        )

    def _keyword_classify(self, question: str) -> TaskType:
        """基于关键词的快速分类（高优先级关键词胜出）"""
        q_lower = question.lower()
        scores: dict[TaskType, int] = {}

        # Priority weights: more specific types get higher weight
        _PRIORITY = {
            TaskType.EQUATION_SOLVING: 3,
            TaskType.CALCULUS: 3,
            TaskType.PROOF: 3,
            TaskType.PROBABILITY: 3,
            TaskType.LINEAR_ALGEBRA: 3,
            TaskType.COMBINATORICS: 3,
            TaskType.NUMBER_THEORY: 2,
            TaskType.CALCULATION: 1,  # Generic — lower priority
            TaskType.GENERAL: 0,
        }

        for keyword, task_type in _KEYWORD_MAP.items():
            if keyword in q_lower:
                weight = _PRIORITY.get(task_type, 1)
                scores[task_type] = scores.get(task_type, 0) + weight

        if scores:
            best = max(scores, key=scores.get)  # type: ignore
            return best
        return TaskType.GENERAL

    def _llm_classify(self, question: str) -> TaskType:
        """使用 LLM 分类"""
        assert self.llm is not None
        result = self.llm.chat_structured(
            system_prompt=ROUTER_SYSTEM,
            user_prompt=ROUTER_USER.format(question=question),
        )
        task_type_str = result.get("task_type", "general")
        try:
            return TaskType(task_type_str)
        except ValueError:
            logger.warning("Unknown task type from LLM: %s", task_type_str)
            return TaskType.GENERAL
