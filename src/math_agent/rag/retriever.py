"""
KnowledgeRetriever — RAG 检索器

核心能力:
  - 从本地知识库和经验库中检索相关信息
  - 将检索结果格式化为 Prompt 上下文
  - 结合 LLM embedding（可选）或关键词匹配进行相似度检索
  - 在本地知识不足时触发 Web 搜索回退

技能描述:
─────────────────────────────────────────────
名称: KnowledgeRetriever (知识检索器)
角色: RAG 检索管道
核心能力:
  1. 多源检索     — 同时搜索知识库 + 经验库
  2. 上下文构建   — 将检索结果格式化为 Prompt 段落
  3. 回退决策     — 判断本地知识是否充足，不足则触发 Web
  4. 相关性排序   — 综合多维度得分排序
交互方式:
  Planner → retrieve_context() 获取背景知识
  Orchestrator → 判断是否需要 Web 搜索
─────────────────────────────────────────────
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from math_agent.knowledge.store import KnowledgeStore, KnowledgeEntry
from math_agent.knowledge.experience import ExperienceManager, StrategyRecommendation

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """检索结果"""
    knowledge_entries: list[KnowledgeEntry]
    strategy_recommendations: list[StrategyRecommendation]
    failure_warnings: list[str]
    context_text: str
    is_sufficient: bool  # 本地知识是否充足
    confidence_score: float  # 检索置信度


class KnowledgeRetriever:
    """
    RAG 检索器

    Pipeline:
    1. 接收数学问题和题型
    2. 在本地知识库中检索相似问题
    3. 在经验库中获取策略推荐
    4. 评估检索结果充分性
    5. 拼装上下文文本
    """

    # 本地知识充足的阈值
    SUFFICIENCY_THRESHOLD = 0.5  # 至少有一个条目相关度超过此值
    MIN_CONFIDENCE = 0.3  # 最低置信度要求

    def __init__(
        self,
        knowledge_store: KnowledgeStore,
        experience_manager: ExperienceManager,
    ):
        self.knowledge_store = knowledge_store
        self.experience_manager = experience_manager

    def retrieve_context(
        self,
        question: str,
        task_type: str,
        top_k: int = 3,
    ) -> RetrievalResult:
        """
        检索本地知识 + 经验，返回格式化上下文

        Args:
            question: 原始数学问题
            task_type: 题型
            top_k: 最多返回的知识条目数

        Returns:
            RetrievalResult with context_text for prompt insertion
        """
        # 1. 知识库检索
        keywords = self.knowledge_store._extract_keywords(question)
        entries = self.knowledge_store.search(
            question=question,
            task_type=task_type,
            keywords=keywords,
            top_k=top_k,
            min_confidence=self.MIN_CONFIDENCE,
        )

        # 2. 经验推荐
        recommendations = self.experience_manager.get_recommendations(task_type)

        # 3. 失败警告
        warnings = self.experience_manager.get_failure_warnings(task_type)
        warning_texts = [
            f"⚠ 避免: {w.tool_used} → {w.failure_reason} ({w.suggestion})"
            for w in warnings
        ]

        # 4. 评估充分性
        is_sufficient, confidence = self._evaluate_sufficiency(entries, recommendations)

        # 5. 构建上下文文本
        context_text = self._build_context_text(
            entries, recommendations, warning_texts, question,
        )

        return RetrievalResult(
            knowledge_entries=entries,
            strategy_recommendations=recommendations,
            failure_warnings=warning_texts,
            context_text=context_text,
            is_sufficient=is_sufficient,
            confidence_score=confidence,
        )

    def _evaluate_sufficiency(
        self,
        entries: list[KnowledgeEntry],
        recommendations: list[StrategyRecommendation],
    ) -> tuple[bool, float]:
        """评估本地知识是否充足"""
        if not entries and not recommendations:
            return False, 0.0

        # 知识条目评分
        kb_score = 0.0
        if entries:
            # 最高置信度条目
            max_conf = max(e.confidence for e in entries)
            kb_score = min(max_conf, 1.0) * 0.6

        # 经验推荐评分
        exp_score = 0.0
        if recommendations:
            best = recommendations[0]
            exp_score = best.success_rate * 0.4

        total = kb_score + exp_score
        is_sufficient = total >= self.SUFFICIENCY_THRESHOLD

        return is_sufficient, total

    def _build_context_text(
        self,
        entries: list[KnowledgeEntry],
        recommendations: list[StrategyRecommendation],
        warnings: list[str],
        question: str,
    ) -> str:
        """构建 Prompt 上下文段落"""
        parts = []

        if entries:
            parts.append("=== 相关历史知识 ===")
            for i, entry in enumerate(entries, 1):
                parts.append(f"\n[知识 {i}] (置信度: {entry.confidence:.2f})")
                parts.append(f"  问题: {entry.question}")
                parts.append(f"  答案: {entry.answer}")
                parts.append(f"  题型: {entry.task_type}")
                if entry.strategy_used:
                    parts.append(f"  策略: {entry.strategy_used}")

        if recommendations:
            parts.append("\n=== 推荐策略 ===")
            for i, rec in enumerate(recommendations, 1):
                tools_str = " → ".join(rec.tool_sequence) if rec.tool_sequence else "default"
                parts.append(
                    f"  [{i}] {tools_str} "
                    f"(成功率: {rec.success_rate:.0%}, "
                    f"基于 {rec.sample_count} 次, "
                    f"平均置信度: {rec.avg_confidence:.2f})"
                )

        if warnings:
            parts.append("\n=== 失败模式警告 ===")
            parts.extend(f"  {w}" for w in warnings)

        return "\n".join(parts) if parts else ""
