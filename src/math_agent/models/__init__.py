"""
数据模型层 — 系统所有核心数据结构的定义

本包定义了三类核心模型：

- **中间表示 (IR)**: :class:`IRStep`、:class:`IRPlan`、:class:`ToolName`
  将数学运算抽象为结构化执行计划，每一步对应一个可验证的工具调用。

- **任务类型 (Task)**: :class:`TaskType`、:class:`MathTask`
  9 种数学题型的枚举分类，由 Router 智能体自动识别。

- **结果模型 (Result)**: :class:`StepResult`、:class:`FinalResult`、:class:`VerificationRecord`
  把"答案"视为可验证对象，每个结果附带验证方式与通过状态。
"""

from math_agent.models.ir import *  # noqa: F401,F403
from math_agent.models.task import *  # noqa: F401,F403
from math_agent.models.result import *  # noqa: F401,F403
