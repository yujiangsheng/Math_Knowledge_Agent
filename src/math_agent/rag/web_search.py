"""
WebSearchFallback — Web 搜索回退

核心能力:
  - 当 LLM 和本地知识库无法提供有效信息时，搜索互联网
  - 支持多搜索后端：DuckDuckGo (免费)、Google Custom Search (API)
  - 提取数学相关页面内容
  - 将搜索结果格式化为 Prompt 上下文

技能描述:
─────────────────────────────────────────────
名称: WebSearchFallback (Web 搜索回退)
角色: 外部知识获取
核心能力:
  1. 多引擎搜索   — DuckDuckGo / Google Custom Search
  2. 数学过滤     — 过滤非数学内容，提取关键信息
  3. 上下文格式化 — 生成可嵌入 Prompt 的文本
  4. 结果缓存     — 避免重复请求
交互方式:
  Orchestrator → search() 执行搜索
  KnowledgeStore → 搜索结果可选择性存入知识库
─────────────────────────────────────────────
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_DIR = Path.home() / ".math_agent" / "web_cache"


@dataclass
class SearchResult:
    """搜索结果"""
    title: str
    url: str
    snippet: str
    content: str = ""
    relevance_score: float = 0.0
    source: str = "web"


@dataclass
class WebSearchResponse:
    """Web 搜索响应"""
    query: str
    results: list[SearchResult] = field(default_factory=list)
    context_text: str = ""
    cached: bool = False
    error: str = ""


class WebSearchFallback:
    """
    Web 搜索回退器

    搜索优先级:
    1. 检查本地缓存
    2. 使用 DuckDuckGo (无需 API key)
    3. 使用 Google Custom Search (需要 API key)
    4. 格式化搜索结果
    """

    CACHE_TTL = 86400 * 7  # 缓存 7 天

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        google_api_key: str | None = None,
        google_cx: str | None = None,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.google_api_key = google_api_key or os.getenv("GOOGLE_API_KEY", "")
        self.google_cx = google_cx or os.getenv("GOOGLE_CX", "")

    def search(
        self,
        query: str,
        task_type: str = "general",
        max_results: int = 5,
    ) -> WebSearchResponse:
        """
        搜索 Web

        Args:
            query: 搜索查询
            task_type: 题型（用于优化搜索词）
            max_results: 最大结果数

        Returns:
            WebSearchResponse
        """
        # 优化搜索查询
        optimized_query = self._optimize_query(query, task_type)

        # 检查缓存
        cached = self._check_cache(optimized_query)
        if cached:
            return cached

        # 搜索
        response = self._duckduckgo_search(optimized_query, max_results)

        # 如果 DDG 失败且有 Google API，用 Google
        if not response.results and self.google_api_key:
            response = self._google_search(optimized_query, max_results)

        # 格式化上下文
        if response.results:
            response.context_text = self._format_context(response.results)
            self._save_cache(optimized_query, response)

        return response

    def _optimize_query(self, query: str, task_type: str) -> str:
        """为数学搜索优化查询词"""
        # 对中文问题添加英文关键词
        type_keywords = {
            "calculus": "calculus integral derivative",
            "equation_solving": "solve equation solution",
            "linear_algebra": "matrix eigenvalue linear algebra",
            "probability": "probability statistics",
            "combinatorics": "combinatorics counting",
            "number_theory": "number theory prime",
            "proof": "mathematical proof theorem",
        }
        suffix = type_keywords.get(task_type, "mathematics")
        # 如果查询主要是中文，添加 "数学" 关键词
        has_chinese = bool(re.search(r"[\u4e00-\u9fff]", query))
        if has_chinese:
            return f"{query} 数学解法"
        return f"{query} {suffix}"

    # ── DuckDuckGo 搜索 ──────────────────────────────

    def _duckduckgo_search(
        self, query: str, max_results: int,
    ) -> WebSearchResponse:
        """使用 DuckDuckGo 搜索（html 模式免费）"""
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            logger.warning(
                "duckduckgo-search not installed. Run: pip install duckduckgo-search"
            )
            return WebSearchResponse(query=query, error="duckduckgo-search not installed")

        try:
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    results.append(SearchResult(
                        title=r.get("title", ""),
                        url=r.get("href", r.get("link", "")),
                        snippet=r.get("body", r.get("snippet", "")),
                        source="duckduckgo",
                    ))

            # 为结果打分
            self._score_results(results, query)

            return WebSearchResponse(query=query, results=results)
        except Exception as exc:
            logger.warning("DuckDuckGo search failed: %s", exc)
            return WebSearchResponse(query=query, error=str(exc))

    # ── Google Custom Search ──────────────────────────

    def _google_search(
        self, query: str, max_results: int,
    ) -> WebSearchResponse:
        """使用 Google Custom Search API"""
        if not self.google_api_key or not self.google_cx:
            return WebSearchResponse(query=query, error="Google API key not configured")

        try:
            import urllib.request
            import urllib.parse

            params = urllib.parse.urlencode({
                "key": self.google_api_key,
                "cx": self.google_cx,
                "q": query,
                "num": min(max_results, 10),
            })
            url = f"https://www.googleapis.com/customsearch/v1?{params}"

            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            results = []
            for item in data.get("items", []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    source="google",
                ))

            self._score_results(results, query)
            return WebSearchResponse(query=query, results=results)
        except Exception as exc:
            logger.warning("Google search failed: %s", exc)
            return WebSearchResponse(query=query, error=str(exc))

    # ── 评分与格式化 ──────────────────────────────────

    def _score_results(self, results: list[SearchResult], query: str) -> None:
        """为搜索结果评分"""
        query_words = set(query.lower().split())
        math_indicators = {
            "theorem", "proof", "formula", "equation", "integral",
            "derivative", "matrix", "probability", "solution",
            "定理", "证明", "公式", "方程", "积分", "导数", "矩阵", "概率", "解",
        }
        for r in results:
            text = f"{r.title} {r.snippet}".lower()
            text_words = set(text.split())

            # 查询词匹配
            overlap = len(query_words & text_words)
            word_score = overlap / max(len(query_words), 1) * 0.5

            # 数学相关性
            math_overlap = len(math_indicators & text_words)
            math_score = min(math_overlap * 0.15, 0.5)

            r.relevance_score = word_score + math_score

        results.sort(key=lambda x: x.relevance_score, reverse=True)

    def _format_context(self, results: list[SearchResult]) -> str:
        """格式化搜索结果为 Prompt 上下文"""
        parts = ["=== Web 搜索结果 ==="]
        for i, r in enumerate(results, 1):
            parts.append(f"\n[来源 {i}] {r.title}")
            parts.append(f"  URL: {r.url}")
            parts.append(f"  摘要: {r.snippet}")
        return "\n".join(parts)

    # ── 缓存 ────────────────────────────────────────────

    def _cache_key(self, query: str) -> str:
        return hashlib.md5(query.encode("utf-8")).hexdigest()

    def _check_cache(self, query: str) -> WebSearchResponse | None:
        key = self._cache_key(query)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if time.time() - data.get("timestamp", 0) < self.CACHE_TTL:
                    results = [SearchResult(**r) for r in data.get("results", [])]
                    return WebSearchResponse(
                        query=query,
                        results=results,
                        context_text=data.get("context_text", ""),
                        cached=True,
                    )
            except Exception:
                pass
        return None

    def _save_cache(self, query: str, response: WebSearchResponse) -> None:
        key = self._cache_key(query)
        cache_file = self.cache_dir / f"{key}.json"
        try:
            data = {
                "timestamp": time.time(),
                "query": query,
                "results": [
                    {"title": r.title, "url": r.url, "snippet": r.snippet,
                     "content": r.content, "relevance_score": r.relevance_score,
                     "source": r.source}
                    for r in response.results
                ],
                "context_text": response.context_text,
            }
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.warning("Failed to cache search result: %s", exc)
