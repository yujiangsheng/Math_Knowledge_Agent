"""
工具层 — 20 种数学计算与验证工具

本包提供系统所有可调用的数学工具：

- **CAS 工具 (14 个)**: 基于 SymPy 的符号计算引擎，
  支持化简、求解、积分、求导、极限、级数、因式分解、矩阵运算等。

- **数值工具 (4 个)**: 基于 mpmath/NumPy 的高精度数值计算，
  支持任意精度求值、Newton 求根、数值积分、蒙特卡洛仿真。

- **形式化验证工具 (2 个)**: 基于 Lean 4 + Mathlib 的形式化证明，
  将 SymPy 表达式翻译为 Lean 语法并编译验证。

核心组件:
    - :class:`ToolRegistry`: 工具注册表（单例），管理工具的注册与查找
    - :class:`ToolExecutor`: 工具执行器，将 IR 步骤转为实际工具调用
"""

from math_agent.tools.registry import ToolRegistry  # noqa: F401
from math_agent.tools.executor import ToolExecutor  # noqa: F401
