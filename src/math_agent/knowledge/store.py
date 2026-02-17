"""
KnowledgeStore — 本地持久化知识库

核心能力:
  - 存储已验证的数学问题、解法、中间步骤
  - 基于语义指纹去重（避免重复积累）
  - 支持按题型/关键词/表达式检索
  - 提供"经验回放"——相似问题的已验证解法
  - JSON 文件持久化，无外部 DB 依赖

知识条目结构:
  KnowledgeEntry = {
    id, fingerprint, question, task_type,
    plan (IRPlan), steps (StepResults), answer,
    verification_summary, confidence,
    keywords, expressions, created_at, access_count
  }
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_DEFAULT_KB_DIR = Path.home() / ".math_agent" / "knowledge"


class KnowledgeEntry(BaseModel):
    """单条知识条目"""
    id: str = Field(..., description="唯一 ID (SHA256 指纹)")
    fingerprint: str = Field(..., description="语义指纹，用于去重")
    question: str = Field(..., description="原始问题")
    question_normalized: str = Field(default="", description="标准化问题（去空格/标点）")
    task_type: str = Field(default="general")
    plan_json: dict[str, Any] = Field(default_factory=dict, description="IRPlan 序列化")
    steps_json: list[dict[str, Any]] = Field(default_factory=list, description="StepResult 序列化")
    answer: str = Field(default="")
    answer_latex: str = Field(default="")
    precision: str = Field(default="exact")
    confidence: float = Field(default=0.0)
    verification_summary: list[dict[str, Any]] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    expressions: list[str] = Field(default_factory=list, description="涉及的数学表达式")
    strategy_used: str = Field(default="", description="使用的求解策略")
    created_at: float = Field(default_factory=time.time)
    last_accessed: float = Field(default_factory=time.time)
    access_count: int = Field(default=0)
    source: str = Field(default="self", description="知识来源: self/rag/web")


class KnowledgeStore:
    """
    本地持久化知识库

    技能描述:
    ─────────────────────────────────────────────
    名称: KnowledgeStore (知识存储器)
    角色: 长期记忆与经验管理
    核心能力:
      1. 持久化存储 — 将已验证的解题记录存入本地 JSON
      2. 语义去重   — 通过标准化指纹避免重复知识条目
      3. 相似检索   — 按题型/关键词/表达式匹配历史知识
      4. 访问追踪   — 记录知识使用频次，用于经验优先级
    交互方式:
      Orchestrator → save() 存入新知识
      Planner → search() 查找可复用的解法
    ─────────────────────────────────────────────
    """

    def __init__(self, kb_dir: str | Path | None = None):
        self.kb_dir = Path(kb_dir) if kb_dir else _DEFAULT_KB_DIR
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.kb_dir / "index.json"
        self._index: dict[str, KnowledgeEntry] = {}
        self._load_index()

    # ── 持久化 ──────────────────────────────────────────

    def _load_index(self) -> None:
        """加载索引"""
        if self._index_path.exists():
            try:
                with open(self._index_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                for k, v in raw.items():
                    self._index[k] = KnowledgeEntry(**v)
                logger.info("Loaded %d knowledge entries", len(self._index))
            except Exception as exc:
                logger.warning("Failed to load knowledge index: %s", exc)
                self._index = {}

    def _save_index(self) -> None:
        """保存索引"""
        try:
            raw = {k: v.model_dump() for k, v in self._index.items()}
            with open(self._index_path, "w", encoding="utf-8") as f:
                json.dump(raw, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.error("Failed to save knowledge index: %s", exc)

    # ── 指纹与去重 ──────────────────────────────────────

    @staticmethod
    def _normalize_question(question: str) -> str:
        """标准化问题文本，用于指纹"""
        q = question.strip().lower()
        q = re.sub(r"\s+", " ", q)
        q = re.sub(r"[，。？！、；：""''（）【】]", "", q)  # 去中文标点
        q = re.sub(r"[,.?!;:\"'()\[\]{}]", "", q)  # 去英文标点
        return q

    @staticmethod
    def _compute_fingerprint(normalized: str, task_type: str) -> str:
        """计算语义指纹"""
        payload = f"{task_type}::{normalized}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _extract_keywords(self, question: str) -> list[str]:
        """提取关键词"""
        # 数学符号和常用词
        keywords = []
        patterns = [
            r"(?:sin|cos|tan|log|ln|exp|sqrt|abs)",
            r"(?:矩阵|行列式|特征值|逆矩阵|秩)",
            r"(?:积分|微分|导数|极限|级数|收敛)",
            r"(?:方程|不等式|等式|恒等式)",
            r"(?:概率|期望|方差|分布|独立)",
            r"(?:排列|组合|阶乘|二项式)",
            r"(?:素数|整除|模|余数|最大公约数)",
            r"(?:化简|展开|因式分解|分解)",
            r"(?:证明|prove|proof)",
        ]
        q_lower = question.lower()
        for pattern in patterns:
            matches = re.findall(pattern, q_lower)
            keywords.extend(matches)

        # 提取数学表达式片段
        expr_patterns = re.findall(r"[a-zA-Z_]\w*(?:\*\*\d+)?(?:\([^)]*\))?", question)
        keywords.extend(expr_patterns[:10])

        return list(set(keywords))

    def _extract_expressions(self, question: str, plan_json: dict) -> list[str]:
        """提取数学表达式"""
        expressions = []
        # From plan steps
        for step in plan_json.get("steps", []):
            expr = step.get("expression", "")
            if expr:
                expressions.append(expr)
        # From question — simple extraction
        math_exprs = re.findall(r"[a-zA-Z_]\w*(?:\*\*\d+|\^\d+)?(?:\([^)]*\))?", question)
        expressions.extend(math_exprs[:5])
        return list(set(expressions))

    # ── 存储 ────────────────────────────────────────────

    def save(
        self,
        question: str,
        task_type: str,
        plan_json: dict[str, Any],
        steps_json: list[dict[str, Any]],
        answer: str,
        confidence: float,
        **kwargs: Any,
    ) -> KnowledgeEntry | None:
        """
        保存知识条目（自动去重）

        Returns:
            KnowledgeEntry if saved (new), None if duplicate
        """
        normalized = self._normalize_question(question)
        fingerprint = self._compute_fingerprint(normalized, task_type)

        # 去重检查
        if fingerprint in self._index:
            existing = self._index[fingerprint]
            # 如果新结果置信度更高，更新
            if confidence > existing.confidence:
                logger.info("Updating knowledge entry (higher confidence): %s", fingerprint)
                existing.answer = answer
                existing.confidence = confidence
                existing.steps_json = steps_json
                existing.plan_json = plan_json
                existing.verification_summary = kwargs.get("verification_summary", [])
                existing.last_accessed = time.time()
                self._save_index()
                return existing
            else:
                logger.debug("Duplicate knowledge entry skipped: %s", fingerprint)
                return None

        entry = KnowledgeEntry(
            id=fingerprint,
            fingerprint=fingerprint,
            question=question,
            question_normalized=normalized,
            task_type=task_type,
            plan_json=plan_json,
            steps_json=steps_json,
            answer=answer,
            answer_latex=kwargs.get("answer_latex", ""),
            precision=kwargs.get("precision", "exact"),
            confidence=confidence,
            verification_summary=kwargs.get("verification_summary", []),
            keywords=self._extract_keywords(question),
            expressions=self._extract_expressions(question, plan_json),
            strategy_used=kwargs.get("strategy_used", ""),
            source=kwargs.get("source", "self"),
        )

        self._index[fingerprint] = entry
        self._save_index()
        logger.info("Saved new knowledge entry: %s (%s)", fingerprint, question[:50])
        return entry

    # ── 检索 ────────────────────────────────────────────

    def search(
        self,
        question: str | None = None,
        task_type: str | None = None,
        keywords: list[str] | None = None,
        expression: str | None = None,
        top_k: int = 5,
        min_confidence: float = 0.0,
    ) -> list[KnowledgeEntry]:
        """
        多维度检索知识条目

        Args:
            question: 问题文本（模糊匹配）
            task_type: 题型筛选
            keywords: 关键词列表（任一匹配）
            expression: 数学表达式（子串匹配）
            top_k: 返回数量上限
            min_confidence: 最低置信度

        Returns:
            按相关性排序的知识条目列表
        """
        candidates: list[tuple[float, KnowledgeEntry]] = []

        for entry in self._index.values():
            if entry.confidence < min_confidence:
                continue
            if task_type and entry.task_type != task_type:
                continue

            score = 0.0

            # 问题相似度（简单 Jaccard）
            if question:
                q_norm = self._normalize_question(question)
                q_words = set(q_norm.split())
                e_words = set(entry.question_normalized.split())
                if q_words and e_words:
                    jaccard = len(q_words & e_words) / len(q_words | e_words)
                    score += jaccard * 5.0

                # 精确指纹匹配
                fp = self._compute_fingerprint(q_norm, entry.task_type)
                if fp == entry.fingerprint:
                    score += 10.0  # 完全匹配

            # 关键词匹配
            if keywords:
                entry_kw_set = set(entry.keywords)
                matches = len(set(keywords) & entry_kw_set)
                if entry_kw_set:
                    score += (matches / len(entry_kw_set)) * 3.0

            # 表达式匹配
            if expression:
                for expr in entry.expressions:
                    if expression in expr or expr in expression:
                        score += 2.0
                        break

            # 置信度加权
            score += entry.confidence * 1.0
            # 访问频次加权（常用知识优先）
            score += min(entry.access_count * 0.1, 1.0)

            if score > 0:
                candidates.append((score, entry))

        # Sort by score descending
        candidates.sort(key=lambda x: x[0], reverse=True)

        results = []
        for _, entry in candidates[:top_k]:
            entry.access_count += 1
            entry.last_accessed = time.time()
            results.append(entry)

        if results:
            self._save_index()

        return results

    def get_by_fingerprint(self, question: str, task_type: str) -> KnowledgeEntry | None:
        """精确指纹查找"""
        normalized = self._normalize_question(question)
        fingerprint = self._compute_fingerprint(normalized, task_type)
        entry = self._index.get(fingerprint)
        if entry:
            entry.access_count += 1
            entry.last_accessed = time.time()
            self._save_index()
        return entry

    # ── 统计 ────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """知识库统计"""
        if not self._index:
            return {"total": 0}

        by_type: dict[str, int] = {}
        by_source: dict[str, int] = {}
        total_confidence = 0.0

        for e in self._index.values():
            by_type[e.task_type] = by_type.get(e.task_type, 0) + 1
            by_source[e.source] = by_source.get(e.source, 0) + 1
            total_confidence += e.confidence

        return {
            "total": len(self._index),
            "by_type": by_type,
            "by_source": by_source,
            "avg_confidence": total_confidence / len(self._index) if self._index else 0,
        }

    def clear(self) -> None:
        """清空知识库"""
        self._index.clear()
        self._save_index()
