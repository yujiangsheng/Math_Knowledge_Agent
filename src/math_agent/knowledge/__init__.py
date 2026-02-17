"""
知识层 — 本地知识库与演化学习系统

本包实现了知识积累与经验演化功能，让系统越用越聪明。

核心组件:
    - :class:`KnowledgeStore`: 知识库管理器
      - JSON 文件持久化存储 (默认 ``~/.math_agent/knowledge/``)
      - SHA256 语义指纹去重，避免重复存储同一问题
      - 多维检索: 按题型、关键词、表达式查找历史解法
      - 访问追踪: 记录每条知识的创建/修改/访问时间

    - :class:`ExperienceManager`: 经验管理器
      - 策略学习: 记录每种 (题型, 工具序列) 的成功率
      - 失败模式: 记录失败原因与规避建议
      - 策略推荐: 基于历史成功率推荐最优工具组合
"""

from math_agent.knowledge.store import KnowledgeStore  # noqa: F401
from math_agent.knowledge.experience import ExperienceManager  # noqa: F401
