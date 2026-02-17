"""
智能体层 — 多智能体协作的核心决策组件

本包包含三个核心智能体：

- **Router (题型路由器)**: 60+ 关键词快速分类 + LLM 深度识别，
  将自然语言数学问题映射为 9 种 :class:`TaskType`。

- **Planner (解题规划器)**: 根据题型生成结构化执行计划 (:class:`IRPlan`)，
  支持 LLM 规划和 6 种内置规则策略，失败时可重规划。

- **Critic (质量审查器)**: 4 项规则审查 + LLM 深度审查，
  检测步骤失败、验证不通过、精度不匹配等问题，提出回溯建议。
"""

from math_agent.agents.planner import Planner  # noqa: F401
from math_agent.agents.critic import Critic  # noqa: F401
from math_agent.agents.router import TaskRouter  # noqa: F401
