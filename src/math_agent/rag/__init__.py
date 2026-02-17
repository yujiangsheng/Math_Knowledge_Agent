"""
RAG 检索层 — 检索增强生成与 Web 搜索回退

本包实现了多源知识检索管线：

检索流程::

    新问题 → 本地知识库检索 → 充足？ ─是→ 注入 Planner 上下文
                                 └─否→ Web 搜索 → 注入 Planner 上下文

核心组件:
    - :class:`KnowledgeRetriever`: 多源检索器
      - 整合 KnowledgeStore + ExperienceManager 的检索结果
      - 自动评估知识充分性 (阈值 0.5)
      - 构建结构化上下文注入 Planner

    - :class:`WebSearchFallback`: Web 搜索回退
      - 支持 DuckDuckGo (免费) 和 Google Custom Search (API)
      - 数学内容过滤: 优先保留含公式的页面
      - 本地缓存: 7 天 TTL，避免重复搜索
"""

from math_agent.rag.retriever import KnowledgeRetriever  # noqa: F401
from math_agent.rag.web_search import WebSearchFallback  # noqa: F401
