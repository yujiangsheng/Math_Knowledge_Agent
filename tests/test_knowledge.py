"""
Tests for Knowledge Store and Experience Manager
"""

import json
import tempfile
from pathlib import Path

import pytest

from math_agent.knowledge.store import KnowledgeStore, KnowledgeEntry
from math_agent.knowledge.experience import (
    ExperienceManager,
    StrategyRecord,
    StrategyRecommendation,
)


class TestKnowledgeStore:
    """知识库测试"""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.store = KnowledgeStore(kb_dir=self.tmpdir)

    def test_save_and_retrieve(self):
        """保存并检索知识"""
        entry = self.store.save(
            question="求解 x^2 - 5x + 6 = 0",
            task_type="equation_solving",
            plan_json={"steps": [{"tool": "sympy_solve", "expression": "x**2 - 5*x + 6"}]},
            steps_json=[{"step_id": 1, "output": "[2, 3]"}],
            answer="[2, 3]",
            confidence=0.95,
        )
        assert entry is not None
        assert entry.answer == "[2, 3]"
        assert entry.confidence == 0.95

    def test_deduplication(self):
        """重复知识去重"""
        self.store.save(
            question="求解 x^2 - 5x + 6 = 0",
            task_type="equation_solving",
            plan_json={},
            steps_json=[],
            answer="[2, 3]",
            confidence=0.9,
        )
        # Same question again with lower confidence — should be skipped
        result = self.store.save(
            question="求解 x^2 - 5x + 6 = 0",
            task_type="equation_solving",
            plan_json={},
            steps_json=[],
            answer="[2, 3]",
            confidence=0.8,
        )
        assert result is None  # Duplicate skipped

    def test_dedup_update_higher_confidence(self):
        """高置信度应更新"""
        self.store.save(
            question="求解 x^2 - 5x + 6 = 0",
            task_type="equation_solving",
            plan_json={},
            steps_json=[],
            answer="[2, 3]",
            confidence=0.7,
        )
        result = self.store.save(
            question="求解 x^2 - 5x + 6 = 0",
            task_type="equation_solving",
            plan_json={},
            steps_json=[],
            answer="[2, 3]",
            confidence=0.95,
        )
        assert result is not None
        assert result.confidence == 0.95

    def test_search_by_question(self):
        """按问题搜索"""
        self.store.save(
            question="计算 integrate(sin(x), x)",
            task_type="calculus",
            plan_json={},
            steps_json=[],
            answer="-cos(x)",
            confidence=0.9,
        )
        self.store.save(
            question="求解 x^2 = 4",
            task_type="equation_solving",
            plan_json={},
            steps_json=[],
            answer="[-2, 2]",
            confidence=0.8,
        )
        results = self.store.search(question="计算积分 sin(x)")
        assert len(results) >= 1

    def test_search_by_task_type(self):
        """按题型筛选"""
        self.store.save(
            question="计算 diff(x**3, x)",
            task_type="calculus",
            plan_json={},
            steps_json=[],
            answer="3*x**2",
            confidence=0.9,
        )
        self.store.save(
            question="solve x^2 = 1",
            task_type="equation_solving",
            plan_json={},
            steps_json=[],
            answer="[-1, 1]",
            confidence=0.9,
        )
        results = self.store.search(task_type="calculus")
        assert all(r.task_type == "calculus" for r in results)

    def test_fingerprint_exact_match(self):
        """精确指纹匹配"""
        self.store.save(
            question="solve x**2 - 1 = 0",
            task_type="equation_solving",
            plan_json={},
            steps_json=[],
            answer="[-1, 1]",
            confidence=0.9,
        )
        entry = self.store.get_by_fingerprint("solve x**2 - 1 = 0", "equation_solving")
        assert entry is not None
        assert entry.answer == "[-1, 1]"

    def test_persistence(self):
        """持久化和重新加载"""
        self.store.save(
            question="integrate x**2",
            task_type="calculus",
            plan_json={},
            steps_json=[],
            answer="x**3/3",
            confidence=0.85,
        )
        # Create a new store instance pointing to same dir
        store2 = KnowledgeStore(kb_dir=self.tmpdir)
        results = store2.search(question="integrate x**2")
        assert len(results) >= 1

    def test_stats(self):
        """统计信息"""
        self.store.save(
            question="q1", task_type="calculus",
            plan_json={}, steps_json=[], answer="a1", confidence=0.9,
        )
        self.store.save(
            question="q2", task_type="equation_solving",
            plan_json={}, steps_json=[], answer="a2", confidence=0.8,
        )
        stats = self.store.stats()
        assert stats["total"] == 2
        assert "calculus" in stats["by_type"]

    def test_normalize_question(self):
        """问题标准化"""
        n1 = KnowledgeStore._normalize_question("  求解 x^2 = 0  ")
        n2 = KnowledgeStore._normalize_question("求解 x^2 = 0")
        assert n1 == n2

    def test_clear(self):
        """清空知识库"""
        self.store.save(
            question="test", task_type="general",
            plan_json={}, steps_json=[], answer="42", confidence=0.9,
        )
        self.store.clear()
        assert self.store.stats()["total"] == 0


class TestExperienceManager:
    """经验管理器测试"""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.mgr = ExperienceManager(exp_dir=self.tmpdir)

    def test_record_success(self):
        """记录成功经验"""
        self.mgr.record_outcome(
            task_type="equation_solving",
            tool_sequence=["sympy_solve"],
            verification_methods=["substitution"],
            success=True,
            confidence=0.95,
        )
        stats = self.mgr.stats()
        assert stats["total_records"] == 1
        assert stats["overall_success_rate"] == 1.0

    def test_record_failure(self):
        """记录失败经验"""
        self.mgr.record_outcome(
            task_type="calculus",
            tool_sequence=["sympy_integrate"],
            verification_methods=[],
            success=False,
            failure_reason="timeout in symbolic computation",
        )
        warnings = self.mgr.get_failure_warnings("calculus")
        assert len(warnings) == 1
        assert "timeout" in warnings[0].failure_reason.lower()

    def test_recommendations(self):
        """策略推荐"""
        # 多次成功记录
        for _ in range(5):
            self.mgr.record_outcome(
                task_type="equation_solving",
                tool_sequence=["sympy_solve"],
                verification_methods=["substitution"],
                success=True,
                confidence=0.9,
            )
        # 一次失败
        self.mgr.record_outcome(
            task_type="equation_solving",
            tool_sequence=["sympy_custom"],
            verification_methods=[],
            success=False,
        )
        recs = self.mgr.get_recommendations("equation_solving")
        assert len(recs) >= 1
        assert recs[0].tool_sequence == ["sympy_solve"]
        assert recs[0].success_rate > 0.8

    def test_failure_dedup(self):
        """失败模式去重"""
        for _ in range(3):
            self.mgr.record_outcome(
                task_type="calculus",
                tool_sequence=["sympy_integrate"],
                verification_methods=[],
                success=False,
                failure_reason="parse error",
            )
        warnings = self.mgr.get_failure_warnings("calculus")
        assert len(warnings) == 1
        assert warnings[0].count == 3

    def test_persistence(self):
        """持久化"""
        self.mgr.record_outcome(
            task_type="general",
            tool_sequence=["sympy_simplify"],
            verification_methods=["symbolic_equivalence"],
            success=True,
            confidence=0.8,
        )
        mgr2 = ExperienceManager(exp_dir=self.tmpdir)
        assert mgr2.stats()["total_records"] == 1

    def test_clear(self):
        """清空"""
        self.mgr.record_outcome(
            task_type="general", tool_sequence=[], verification_methods=[],
            success=True,
        )
        self.mgr.clear()
        assert self.mgr.stats()["total_records"] == 0
