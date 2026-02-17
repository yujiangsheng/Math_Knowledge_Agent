"""
Tests for RAG retriever and Lean tools
"""

import tempfile
from pathlib import Path

import pytest

from math_agent.knowledge.store import KnowledgeStore
from math_agent.knowledge.experience import ExperienceManager
from math_agent.rag.retriever import KnowledgeRetriever, RetrievalResult
from math_agent.rag.web_search import WebSearchFallback, SearchResult
from math_agent.tools.lean_tool import (
    sympy_to_lean,
    build_lean_theorem,
    is_lean_available,
)


class TestKnowledgeRetriever:
    """RAG 检索器测试"""

    def setup_method(self):
        self.kb_dir = tempfile.mkdtemp()
        self.exp_dir = tempfile.mkdtemp()
        self.store = KnowledgeStore(kb_dir=self.kb_dir)
        self.exp_mgr = ExperienceManager(exp_dir=self.exp_dir)
        self.retriever = KnowledgeRetriever(self.store, self.exp_mgr)

    def test_empty_retrieval(self):
        """空知识库检索"""
        result = self.retriever.retrieve_context("solve x^2 = 0", "equation_solving")
        assert isinstance(result, RetrievalResult)
        assert not result.is_sufficient
        assert result.confidence_score == 0.0

    def test_retrieval_with_knowledge(self):
        """有知识时的检索"""
        self.store.save(
            question="solve x**2 - 4 = 0",
            task_type="equation_solving",
            plan_json={"steps": [{"tool": "sympy_solve"}]},
            steps_json=[],
            answer="[-2, 2]",
            confidence=0.95,
        )
        result = self.retriever.retrieve_context(
            "solve x**2 - 4 = 0", "equation_solving",
        )
        assert len(result.knowledge_entries) >= 1

    def test_retrieval_with_experience(self):
        """有经验时的检索"""
        for _ in range(3):
            self.exp_mgr.record_outcome(
                task_type="calculus",
                tool_sequence=["sympy_integrate"],
                verification_methods=["symbolic_equivalence"],
                success=True,
                confidence=0.9,
            )
        result = self.retriever.retrieve_context("integrate sin(x)", "calculus")
        assert len(result.strategy_recommendations) >= 1

    def test_context_text_format(self):
        """上下文文本格式"""
        self.store.save(
            question="diff(x**3, x)",
            task_type="calculus",
            plan_json={},
            steps_json=[],
            answer="3*x**2",
            confidence=0.9,
        )
        result = self.retriever.retrieve_context("diff(x**3, x)", "calculus")
        if result.knowledge_entries:
            assert "相关历史知识" in result.context_text

    def test_sufficiency_evaluation(self):
        """充分性评估"""
        # High confidence knowledge should make it sufficient
        self.store.save(
            question="test problem",
            task_type="general",
            plan_json={},
            steps_json=[],
            answer="42",
            confidence=0.99,
        )
        result = self.retriever.retrieve_context("test problem", "general")
        # Should be sufficient with high confidence knowledge
        assert result.confidence_score > 0


class TestWebSearchFallback:
    """Web 搜索回退测试"""

    def setup_method(self):
        self.cache_dir = tempfile.mkdtemp()
        self.searcher = WebSearchFallback(cache_dir=self.cache_dir)

    def test_optimize_query_chinese(self):
        """中文查询优化"""
        q = self.searcher._optimize_query("求解方程 x^2 = 4", "equation_solving")
        assert "数学解法" in q

    def test_optimize_query_english(self):
        """英文查询优化"""
        q = self.searcher._optimize_query("integrate sin(x)", "calculus")
        assert "calculus" in q

    def test_score_results(self):
        """搜索结果评分"""
        results = [
            SearchResult(title="Math Theorem", url="http://a.com", snippet="integral formula for sin"),
            SearchResult(title="News Article", url="http://b.com", snippet="latest stock market"),
        ]
        self.searcher._score_results(results, "integral sin formula")
        assert results[0].relevance_score > results[1].relevance_score

    def test_format_context(self):
        """上下文格式化"""
        results = [
            SearchResult(title="Test", url="http://t.com", snippet="A math result"),
        ]
        ctx = self.searcher._format_context(results)
        assert "Web 搜索结果" in ctx
        assert "Test" in ctx

    def test_cache_roundtrip(self):
        """缓存往返"""
        from math_agent.rag.web_search import WebSearchResponse
        resp = WebSearchResponse(
            query="test query",
            results=[SearchResult(title="T", url="http://u", snippet="S")],
            context_text="ctx",
        )
        self.searcher._save_cache("test query", resp)
        cached = self.searcher._check_cache("test query")
        assert cached is not None
        assert cached.cached is True
        assert len(cached.results) == 1


class TestLeanTool:
    """Lean 工具测试"""

    def test_sympy_to_lean_basic(self):
        """基本 SymPy → Lean 转换"""
        assert "^" in sympy_to_lean("x**2 + 1")
        assert "Real.sqrt" in sympy_to_lean("sqrt(x)")
        assert "Real.sin" in sympy_to_lean("sin(x)")

    def test_build_theorem(self):
        """构建 Lean 定理"""
        code = build_lean_theorem("test_thm", "∀ x : ℝ, x + 0 = x", "simp")
        assert "theorem test_thm" in code
        assert "import Mathlib" in code
        assert "simp" in code

    def test_lean_availability_check(self):
        """Lean 可用性检查"""
        # Just check it doesn't raise
        result = is_lean_available()
        assert isinstance(result, bool)
