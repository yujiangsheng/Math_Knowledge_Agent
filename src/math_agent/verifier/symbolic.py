"""
符号等价校验 — Symbolic Equivalence Verification

检查两个表达式是否符号等价: simplify(lhs - rhs) == 0。

验证流程:
  1. 解析两个表达式 (用户期望 vs 系统计算结果)
  2. 计算差值: diff = simplify(expr1 - expr2)
  3. 判断 diff == 0 (精确等价)
  4. 若不为 0，尝试 nsimplify + trigsimp 等深度化简

适用题型: calculation, calculus (积分/导数), 所有表达式比较场景
权重: 0.3 (在整体验证评分中的默认权重)

注意:
  - 某些超越等式 SymPy 无法自动化简为 0，此时需配合数值验证
  - 对于含参表达式，使用 random_point 检验更可靠
"""

from __future__ import annotations

import logging

import sympy
from sympy import Symbol, simplify, S, nsimplify
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

from math_agent.models.result import VerificationMethod, VerificationRecord

logger = logging.getLogger(__name__)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_COMMON_LOCALS = {
    "x": Symbol("x"), "y": Symbol("y"), "z": Symbol("z"), "t": Symbol("t"),
    "n": Symbol("n", integer=True), "k": Symbol("k", integer=True),
    "a": Symbol("a"), "b": Symbol("b"), "c": Symbol("c"),
    "pi": sympy.pi, "e": sympy.E, "I": sympy.I, "oo": sympy.oo,
}


def _parse(expr_str: str) -> sympy.Basic:
    return parse_expr(expr_str, local_dict=_COMMON_LOCALS, transformations=TRANSFORMATIONS)


def verify_symbolic_equivalence(
    expr1: str,
    expr2: str,
) -> VerificationRecord:
    """
    符号等价校验：检查 simplify(expr1 - expr2) == 0

    Args:
        expr1: 表达式 1 (SymPy 语法)
        expr2: 表达式 2 (SymPy 语法)

    Returns:
        VerificationRecord
    """
    try:
        e1 = _parse(expr1)
        e2 = _parse(expr2)
        diff = simplify(e1 - e2)
        passed = diff == S.Zero

        # If simplify alone doesn't work, try more aggressive approaches
        if not passed:
            # Try trigsimp, powsimp, etc.
            diff2 = sympy.trigsimp(diff)
            if diff2 == S.Zero:
                passed = True
                diff = diff2

        if not passed:
            diff3 = sympy.radsimp(diff)
            if diff3 == S.Zero:
                passed = True
                diff = diff3

        if not passed:
            # Try numerical comparison as fallback hint (not proof)
            try:
                num_diff = complex(diff.evalf())
                if abs(num_diff) < 1e-15:
                    # Likely equivalent but simplify couldn't prove it
                    return VerificationRecord(
                        method=VerificationMethod.SYMBOLIC_EQUIVALENCE,
                        passed=True,
                        detail=(
                            f"符号化简差值 = {diff}，数值差值 ≈ {num_diff:.2e}，"
                            f"高度可能等价但符号引擎未完全化简"
                        ),
                        data={"diff_symbolic": str(diff), "diff_numerical": float(abs(num_diff))},
                    )
            except (TypeError, ValueError):
                pass  # Contains free symbols

        return VerificationRecord(
            method=VerificationMethod.SYMBOLIC_EQUIVALENCE,
            passed=passed,
            detail=f"simplify(({expr1}) - ({expr2})) = {diff}" + (" = 0 ✓" if passed else " ≠ 0 ✗"),
            data={"diff": str(diff)},
        )
    except Exception as exc:
        logger.error("Symbolic equivalence verification failed: %s", exc)
        return VerificationRecord(
            method=VerificationMethod.SYMBOLIC_EQUIVALENCE,
            passed=False,
            detail=f"符号等价校验异常: {exc}",
        )
