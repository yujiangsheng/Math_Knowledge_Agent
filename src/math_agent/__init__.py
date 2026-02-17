"""
Math Knowledge Agent — 可验证、可追溯、可控的数学推理工作流系统

本系统基于多智能体协作架构，将数学问题分解为结构化中间表示 (IR)，
通过 SymPy CAS 引擎精确计算，再经多策略验证确保正确性。

核心理念:
    LLM 只做调度与解释，正确性来自外部可验证工具。

架构层次:
    - 理解与任务分解层: Router → Retriever → Planner
    - 执行与验证层:     Executor → Verifier → Critic
    - 知识与演化层:     KnowledgeStore → ExperienceManager → WebSearch
    - 表达与导出层:     Explainer → HTML / LaTeX / PDF

快速使用::

    from math_agent.orchestrator import Orchestrator
    orch = Orchestrator()
    result = orch.solve("求解方程 x**2 - 4 = 0")
    print(result.answer)
"""

__version__ = "0.1.0"
__author__ = "Jiangsheng Yu"
__license__ = "MIT"
