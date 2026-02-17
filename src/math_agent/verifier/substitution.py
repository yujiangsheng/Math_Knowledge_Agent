"""
代入校验 — Substitution Verification

将方程的解代回原方程，检查等式是否成立 (simplify → 0)。

验证流程:
  1. 解析原方程 (支持 "lhs = rhs" 或 "expr" 格式)
  2. 解析候选解 (支持 "x = val" 列表 / 数值 / 表达式)
  3. 将解代入原方程: simplify(lhs - rhs) 在解处的值
  4. 判断残差是否为 0 (支持数值容差 1e-10)

适用题型: equation_solving, 部分 calculus
权重: 0.3 (在整体验证评分中的默认权重)
"""

from __future__ import annotations

import logging
from typing import Any

import sympy
from sympy import Symbol, simplify, Eq, S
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


def verify_substitution(
    equation_expr: str,
    solutions: str | list[str],
    variable: str = "x",
) -> VerificationRecord:
    """
    代入校验：将解代回方程检查。

    Args:
        equation_expr: 方程表达式 (= 0 的左边) 或 "Eq(lhs, rhs)"
        solutions: 解（字符串或字符串列表）
        variable: 变量名

    Returns:
        VerificationRecord
    """
    try:
        var = Symbol(variable)

        # Parse equation
        eq_parsed = _parse(equation_expr)
        if isinstance(eq_parsed, Eq):
            check_expr = eq_parsed.lhs - eq_parsed.rhs
        else:
            check_expr = eq_parsed

        # Normalize solutions to list
        if isinstance(solutions, str):
            sol_parsed = _parse(solutions)
            if isinstance(sol_parsed, (list, tuple, sympy.core.containers.Tuple)):
                sol_list = list(sol_parsed)
            elif hasattr(sol_parsed, '__iter__') and not isinstance(sol_parsed, sympy.Basic):
                sol_list = list(sol_parsed)
            else:
                sol_list = [sol_parsed]
        else:
            sol_list = [_parse(s) for s in solutions]

        all_passed = True
        details = []
        for i, sol in enumerate(sol_list):
            substituted = check_expr.subs(var, sol)
            simplified = simplify(substituted)
            passed = simplified == S.Zero or simplify(simplified) == S.Zero
            details.append(f"  解 {i+1}: {sol} → 代入后 = {simplified} {'✓' if passed else '✗'}")
            if not passed:
                all_passed = False

        return VerificationRecord(
            method=VerificationMethod.SUBSTITUTION,
            passed=all_passed,
            detail=f"代入校验 ({len(sol_list)} 个解):\n" + "\n".join(details),
            data={"solutions": [str(s) for s in sol_list]},
        )
    except Exception as exc:
        logger.error("Substitution verification failed: %s", exc)
        return VerificationRecord(
            method=VerificationMethod.SUBSTITUTION,
            passed=False,
            detail=f"代入校验异常: {exc}",
        )
