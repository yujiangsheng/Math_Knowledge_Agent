"""
ExperienceManager — 经验管理器（演化学习引擎）

核心能力:
  - 从已验证的解题经历中提取策略偏好
  - 学习题型→工具→验证策略的最佳组合
  - 记录失败模式，避免重复踩坑
  - 为 Planner 提供经验驱动的策略推荐

技能描述:
─────────────────────────────────────────────
名称: ExperienceManager (经验管理器)
角色: 演化学习引擎
核心能力:
  1. 策略偏好学习   — 统计每种题型下各工具/策略的成功率
  2. 失败模式记录   — 记录失败原因与回避建议
  3. 策略推荐       — 根据历史经验推荐最优工具组合
  4. 去重与合并     — 避免重复策略条目
交互方式:
  Orchestrator → record_outcome() 记录结果
  Planner → get_recommendations() 获取推荐策略
─────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_DEFAULT_EXP_DIR = Path.home() / ".math_agent" / "experience"


class StrategyRecord(BaseModel):
    """策略执行记录"""
    task_type: str
    tool_sequence: list[str] = Field(default_factory=list, description="工具调用顺序")
    verification_methods: list[str] = Field(default_factory=list)
    success: bool = False
    confidence: float = 0.0
    retries: int = 0
    failure_reason: str = ""
    duration_seconds: float = 0.0
    timestamp: float = Field(default_factory=time.time)


class FailurePattern(BaseModel):
    """失败模式"""
    task_type: str
    tool_used: str
    expression_pattern: str = ""  # 正则或关键模式
    failure_reason: str = ""
    suggestion: str = ""  # 避坑建议
    count: int = 1
    last_seen: float = Field(default_factory=time.time)


class StrategyRecommendation(BaseModel):
    """策略推荐"""
    tool_sequence: list[str]
    verification_methods: list[str]
    success_rate: float
    avg_confidence: float
    sample_count: int
    reason: str = ""


class ExperienceManager:
    """
    经验管理器 — 让智能体具备演化能力

    功能:
      1. 记录每次解题的策略与结果
      2. 统计各题型下策略的成功率
      3. 识别并记录失败模式
      4. 为 Planner 推荐最优策略
    """

    def __init__(self, exp_dir: str | Path | None = None):
        self.exp_dir = Path(exp_dir) if exp_dir else _DEFAULT_EXP_DIR
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self._records_path = self.exp_dir / "strategy_records.json"
        self._failures_path = self.exp_dir / "failure_patterns.json"
        self._records: list[StrategyRecord] = []
        self._failures: list[FailurePattern] = []
        self._load()

    # ── 持久化 ──────────────────────────────────────────

    def _load(self) -> None:
        if self._records_path.exists():
            try:
                with open(self._records_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self._records = [StrategyRecord(**r) for r in raw]
            except Exception as exc:
                logger.warning("Failed to load strategy records: %s", exc)

        if self._failures_path.exists():
            try:
                with open(self._failures_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self._failures = [FailurePattern(**r) for r in raw]
            except Exception as exc:
                logger.warning("Failed to load failure patterns: %s", exc)

        logger.info(
            "Experience loaded: %d records, %d failure patterns",
            len(self._records), len(self._failures),
        )

    def _save(self) -> None:
        try:
            with open(self._records_path, "w", encoding="utf-8") as f:
                json.dump([r.model_dump() for r in self._records], f, ensure_ascii=False, indent=2)
            with open(self._failures_path, "w", encoding="utf-8") as f:
                json.dump([f_.model_dump() for f_ in self._failures], f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.error("Failed to save experience: %s", exc)

    # ── 记录 ────────────────────────────────────────────

    def record_outcome(
        self,
        task_type: str,
        tool_sequence: list[str],
        verification_methods: list[str],
        success: bool,
        confidence: float = 0.0,
        retries: int = 0,
        failure_reason: str = "",
        duration: float = 0.0,
    ) -> None:
        """记录一次解题结果"""
        record = StrategyRecord(
            task_type=task_type,
            tool_sequence=tool_sequence,
            verification_methods=verification_methods,
            success=success,
            confidence=confidence,
            retries=retries,
            failure_reason=failure_reason,
            duration_seconds=duration,
        )
        self._records.append(record)

        # 记录失败模式
        if not success and failure_reason:
            self._record_failure(task_type, tool_sequence, failure_reason)

        self._save()
        logger.debug(
            "Recorded outcome: %s, success=%s, confidence=%.2f",
            task_type, success, confidence,
        )

    def _record_failure(
        self,
        task_type: str,
        tool_sequence: list[str],
        failure_reason: str,
    ) -> None:
        """记录失败模式（去重合并）"""
        tool_str = ",".join(tool_sequence) if tool_sequence else "unknown"

        # 检查是否已有相似失败模式
        for fp in self._failures:
            if (fp.task_type == task_type
                and fp.tool_used == tool_str
                and fp.failure_reason == failure_reason):
                fp.count += 1
                fp.last_seen = time.time()
                return

        # 新的失败模式
        self._failures.append(FailurePattern(
            task_type=task_type,
            tool_used=tool_str,
            failure_reason=failure_reason,
            suggestion=self._generate_suggestion(failure_reason),
        ))

    @staticmethod
    def _generate_suggestion(failure_reason: str) -> str:
        """根据失败原因生成避坑建议"""
        reason_lower = failure_reason.lower()
        if "timeout" in reason_lower:
            return "考虑换用数值方法或简化表达式"
        if "parse" in reason_lower or "syntax" in reason_lower:
            return "检查表达式语法，确保符合 SymPy 格式"
        if "precision" in reason_lower or "approximate" in reason_lower:
            return "需要精确解时避免使用数值工具"
        if "verification" in reason_lower or "验证" in reason_lower:
            return "增加验证步骤或换用更可靠的验证策略"
        if "domain" in reason_lower or "域" in reason_lower:
            return "明确变量域约束（实数/复数/整数）"
        return "尝试换用其他工具或策略"

    # ── 推荐 ────────────────────────────────────────────

    def get_recommendations(
        self,
        task_type: str,
        top_k: int = 3,
    ) -> list[StrategyRecommendation]:
        """
        根据历史经验推荐策略

        分析同类题型下各策略的成功率，推荐最优组合。
        """
        # 按工具序列分组统计
        strategy_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {
            "success_count": 0,
            "total_count": 0,
            "total_confidence": 0.0,
            "verification_methods": set(),
            "tool_sequence": [],
        })

        for record in self._records:
            if record.task_type != task_type:
                continue
            key = ",".join(record.tool_sequence) if record.tool_sequence else "default"
            stats = strategy_stats[key]
            stats["total_count"] += 1
            stats["tool_sequence"] = record.tool_sequence
            if record.success:
                stats["success_count"] += 1
                stats["total_confidence"] += record.confidence
            stats["verification_methods"].update(record.verification_methods)

        recommendations = []
        for key, stats in strategy_stats.items():
            total = stats["total_count"]
            if total == 0:
                continue
            success_rate = stats["success_count"] / total
            avg_conf = (
                stats["total_confidence"] / stats["success_count"]
                if stats["success_count"] > 0 else 0.0
            )
            recommendations.append(StrategyRecommendation(
                tool_sequence=stats["tool_sequence"],
                verification_methods=sorted(stats["verification_methods"]),
                success_rate=success_rate,
                avg_confidence=avg_conf,
                sample_count=total,
                reason=f"历史成功率 {success_rate:.0%} (基于 {total} 次)",
            ))

        # Sort by success_rate * sample weight
        recommendations.sort(
            key=lambda r: r.success_rate * min(r.sample_count, 10) / 10,
            reverse=True,
        )
        return recommendations[:top_k]

    def get_failure_warnings(self, task_type: str) -> list[FailurePattern]:
        """获取该题型的失败模式警告"""
        return [
            fp for fp in self._failures
            if fp.task_type == task_type
        ]

    # ── 统计 ────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """经验统计"""
        total = len(self._records)
        success = sum(1 for r in self._records if r.success)
        by_type: dict[str, dict[str, int]] = {}
        for r in self._records:
            if r.task_type not in by_type:
                by_type[r.task_type] = {"total": 0, "success": 0}
            by_type[r.task_type]["total"] += 1
            if r.success:
                by_type[r.task_type]["success"] += 1

        return {
            "total_records": total,
            "overall_success_rate": success / total if total > 0 else 0.0,
            "by_type": by_type,
            "failure_patterns": len(self._failures),
        }

    def clear(self) -> None:
        """清空经验"""
        self._records.clear()
        self._failures.clear()
        self._save()
