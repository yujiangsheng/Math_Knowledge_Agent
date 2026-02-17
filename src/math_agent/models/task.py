"""
任务类型定义与数学问题分类

本模块定义了 9 种数学题型和用户提交的任务数据结构。
Router 智能体会根据问题文本自动识别题型，选择最优工具组合。

题型分类:
    - CALCULATION: 数值计算、化简
    - EQUATION_SOLVING: 方程/方程组求解
    - PROOF: 数学证明、理论推导
    - COMBINATORICS: 排列组合、计数
    - PROBABILITY: 概率统计、期望方差
    - CALCULUS: 微积分（导数/积分/极限/级数）
    - LINEAR_ALGEBRA: 线性代数（矩阵/特征值/行列式）
    - NUMBER_THEORY: 数论（素数/模运算/整除性）
    - GENERAL: 通用/未分类
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    """数学题型分类"""
    CALCULATION = "calculation"         # 计算 / 化简
    EQUATION_SOLVING = "equation_solving"  # 方程求解
    PROOF = "proof"                     # 证明
    COMBINATORICS = "combinatorics"     # 组合计数
    PROBABILITY = "probability"         # 概率统计
    CALCULUS = "calculus"               # 微积分
    LINEAR_ALGEBRA = "linear_algebra"   # 线性代数
    NUMBER_THEORY = "number_theory"     # 数论
    GENERAL = "general"                 # 通用 / 未分类


class MathTask(BaseModel):
    """用户提交的数学任务"""
    question: str = Field(..., description="用户原始问题")
    task_type: TaskType = Field(
        default=TaskType.GENERAL,
        description="自动识别或用户指定的题型",
    )
    constraints: dict[str, str] = Field(
        default_factory=dict,
        description="额外约束（如变量范围、精度要求）",
    )
    require_exact: bool = Field(
        default=True,
        description="是否要求精确解（默认是）",
    )
