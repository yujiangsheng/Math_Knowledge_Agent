"""
验证层 — 数学系统的灵魂

本包实现了多策略数学验证框架，确保计算结果的正确性。

六种验证策略:
    1. **代入校验** (substitution): 解代回原方程检验，权重 1.5
    2. **符号等价** (symbolic_equivalence): simplify(lhs - rhs) == 0，权重 1.5
    3. **随机点检验** (random_point): 采样 20 个随机点数值比较，权重 1.0
    4. **边界检查** (bounds_check): 概率 ∈ [0,1]、方差 ≥ 0 等，权重 0.8
    5. **数值交叉验证** (numerical_cross): SymPy vs mpmath 高精度比对，权重 1.3
    6. **形式化证明** (formal_proof): Lean 4 + Mathlib 验证，权重 2.0

工作方式:
    根据题型自动选择适用的验证策略组合，加权计算综合置信度。
    置信度范围 [0.0, 1.0]，≥ 0.8 为高可信结果。
"""

from math_agent.verifier.verifier import Verifier  # noqa: F401
