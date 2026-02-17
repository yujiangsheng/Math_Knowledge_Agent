"""
界与维度检查 — Bounds & Dimension Verification

基于数学先验知识的快速健全性检查 (sanity check)。

检查项目:
  1. 概率值检查      — 结果是否在 [0, 1] 区间内
  2. 非负性检查      — 方差、模长、范数等是否 ≥ 0
  3. 有界性检查      — 结果是否为 NaN / ±∞ (非预期情况)
  4. 矩阵维度检查    — 乘法可行性、行列式存在性
  5. 整数性检查      — 组合计数结果是否为非负整数

适用题型: probability, combinatorics, linear_algebra
权重: 0.1 (在整体验证评分中的默认权重)

设计原则:
  - 这是"防错"层，不是"证明正确"层
  - 检测明显不合理的结果，尽早拦截
  - 误报 (false positive) 代价低，漏报 (false negative) 代价高
"""

from __future__ import annotations

import logging
from typing import Any

import sympy
from sympy import Symbol, simplify, S, oo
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


def verify_probability_bounds(result: str) -> VerificationRecord:
    """检查概率值是否在 [0, 1] 范围内"""
    try:
        val = _parse(result)

        # Try numerical evaluation
        try:
            num_val = float(val.evalf())
            in_range = 0.0 <= num_val <= 1.0
            return VerificationRecord(
                method=VerificationMethod.BOUNDS_CHECK,
                passed=in_range,
                detail=f"概率边界检查: P = {num_val:.6f} {'∈ [0,1] ✓' if in_range else '∉ [0,1] ✗'}",
                data={"value": num_val, "check": "probability_bounds"},
            )
        except (TypeError, ValueError):
            # Symbolic — try to prove bounds
            is_nonneg = sympy.ask(sympy.Q.nonnegative(val))
            le_one = sympy.ask(sympy.Q.nonnegative(S.One - val))
            if is_nonneg is True and le_one is True:
                return VerificationRecord(
                    method=VerificationMethod.BOUNDS_CHECK,
                    passed=True,
                    detail=f"概率边界检查 (符号): {val} ∈ [0,1] ✓",
                    data={"check": "probability_bounds"},
                )
            else:
                return VerificationRecord(
                    method=VerificationMethod.BOUNDS_CHECK,
                    passed=False,
                    detail=f"概率边界检查 (符号): 无法确认 {val} ∈ [0,1]",
                    data={"check": "probability_bounds"},
                )
    except Exception as exc:
        logger.error("Probability bounds check failed: %s", exc)
        return VerificationRecord(
            method=VerificationMethod.BOUNDS_CHECK,
            passed=False,
            detail=f"概率边界检查异常: {exc}",
        )


def verify_non_negative(result: str, label: str = "值") -> VerificationRecord:
    """检查结果是否非负（用于方差等）"""
    try:
        val = _parse(result)
        try:
            num_val = float(val.evalf())
            passed = num_val >= 0
            return VerificationRecord(
                method=VerificationMethod.BOUNDS_CHECK,
                passed=passed,
                detail=f"非负检查 ({label}): {num_val:.6f} {'≥ 0 ✓' if passed else '< 0 ✗'}",
                data={"value": num_val, "check": "non_negative"},
            )
        except (TypeError, ValueError):
            is_nonneg = sympy.ask(sympy.Q.nonnegative(val))
            return VerificationRecord(
                method=VerificationMethod.BOUNDS_CHECK,
                passed=is_nonneg is True,
                detail=f"非负检查 ({label}, 符号): {'✓' if is_nonneg else '未确认'}",
                data={"check": "non_negative"},
            )
    except Exception as exc:
        logger.error("Non-negative check failed: %s", exc)
        return VerificationRecord(
            method=VerificationMethod.BOUNDS_CHECK,
            passed=False,
            detail=f"非负检查异常: {exc}",
        )


def verify_matrix_dimensions(
    matrix_expr: str,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
) -> VerificationRecord:
    """检查矩阵维度"""
    try:
        mat = eval(matrix_expr, {"__builtins__": {}}, {
            "Matrix": sympy.Matrix, "Symbol": Symbol, **_COMMON_LOCALS,
        })
        if not isinstance(mat, sympy.Matrix):
            return VerificationRecord(
                method=VerificationMethod.BOUNDS_CHECK,
                passed=False,
                detail=f"维度检查: 结果不是矩阵类型 (type={type(mat).__name__})",
                data={"check": "matrix_dimensions"},
            )

        rows, cols = mat.shape
        checks = []
        all_ok = True
        if expected_rows is not None:
            ok = rows == expected_rows
            checks.append(f"行数 {rows} {'==' if ok else '!='} {expected_rows}")
            all_ok &= ok
        if expected_cols is not None:
            ok = cols == expected_cols
            checks.append(f"列数 {cols} {'==' if ok else '!='} {expected_cols}")
            all_ok &= ok

        return VerificationRecord(
            method=VerificationMethod.BOUNDS_CHECK,
            passed=all_ok,
            detail=f"矩阵维度检查: {rows}×{cols} — " + ", ".join(checks) if checks else f"矩阵维度: {rows}×{cols}",
            data={"rows": rows, "cols": cols, "check": "matrix_dimensions"},
        )
    except Exception as exc:
        logger.error("Matrix dimension check failed: %s", exc)
        return VerificationRecord(
            method=VerificationMethod.BOUNDS_CHECK,
            passed=False,
            detail=f"矩阵维度检查异常: {exc}",
        )
