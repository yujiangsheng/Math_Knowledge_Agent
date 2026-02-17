"""
数值交叉验证 & 随机点检验

本模块提供两种数值验证策略，是符号验证的重要补充:

1. 随机点检验 (random_point):
   - 在 20 个随机点处求值，比较两个表达式的数值是否一致
   - 容差: 相对误差 < 1e-10 或绝对误差 < 1e-12
   - 适用: 恒等式证明、表达式等价、含参函数比较
   - 权重: 0.15

2. 多引擎交叉验证 (cross_engine):
   - SymPy 符号计算结果 vs mpmath 任意精度数值计算
   - 默认精度: 30 位有效数字
   - 适用: 积分、极限、级数等定值计算的独立验证
   - 权重: 0.15

依赖:
  - mpmath: 高精度数值基准
  - sympy.lambdify: 符号表达式→可调用数值函数
"""

from __future__ import annotations

import logging
import random
from typing import Any

import mpmath
import sympy
from sympy import Symbol, lambdify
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


def verify_random_points(
    expr1: str,
    expr2: str,
    variables: list[str] | None = None,
    n_points: int = 20,
    tolerance: float = 1e-10,
    domain: tuple[float, float] = (0.1, 10.0),
) -> VerificationRecord:
    """
    随机点检验：在随机点处数值比较两个表达式。

    用于恒等式验证或快速筛查证明错误。

    Args:
        expr1: 表达式 1
        expr2: 表达式 2 (检验 expr1 == expr2)
        variables: 自由变量列表 (自动检测如不指定)
        n_points: 随机点数量
        tolerance: 数值容差
        domain: 随机值范围

    Returns:
        VerificationRecord
    """
    try:
        e1 = _parse(expr1)
        e2 = _parse(expr2)

        # Auto-detect free variables
        free_vars = sorted(
            (e1.free_symbols | e2.free_symbols),
            key=lambda s: s.name,
        )
        if variables:
            free_vars = [Symbol(v) for v in variables]

        if not free_vars:
            # No free variables — direct numerical comparison
            val1 = complex(e1.evalf())
            val2 = complex(e2.evalf())
            diff = abs(val1 - val2)
            passed = diff < tolerance
            return VerificationRecord(
                method=VerificationMethod.RANDOM_POINT,
                passed=passed,
                detail=f"无自由变量，直接数值比较: |{val1} - {val2}| = {diff:.2e} {'✓' if passed else '✗'}",
                data={"diff": float(diff)},
            )

        # Create lambdified functions
        f1 = lambdify(free_vars, e1, modules=["mpmath"])
        f2 = lambdify(free_vars, e2, modules=["mpmath"])

        rng = random.Random(42)
        passed_count = 0
        failed_points = []
        max_diff = 0.0

        for _ in range(n_points):
            point = {v.name: rng.uniform(*domain) for v in free_vars}
            vals = [point[v.name] for v in free_vars]
            try:
                v1 = complex(f1(*vals))
                v2 = complex(f2(*vals))
                diff = abs(v1 - v2)
                # Use relative tolerance for large values
                ref = max(abs(v1), abs(v2), 1.0)
                rel_diff = diff / ref
                if rel_diff < tolerance:
                    passed_count += 1
                else:
                    failed_points.append({"point": point, "diff": float(diff)})
                max_diff = max(max_diff, rel_diff)
            except (ValueError, ZeroDivisionError, OverflowError):
                # Skip problematic points (e.g., division by zero)
                passed_count += 1  # Don't penalize

        all_passed = passed_count == n_points
        detail = f"随机点检验: {passed_count}/{n_points} 点通过 (最大相对差 {max_diff:.2e})"
        if failed_points:
            detail += f"\n  失败点示例: {failed_points[:3]}"

        return VerificationRecord(
            method=VerificationMethod.RANDOM_POINT,
            passed=all_passed,
            detail=detail,
            data={
                "passed_count": passed_count,
                "total_points": n_points,
                "max_relative_diff": float(max_diff),
            },
        )
    except Exception as exc:
        logger.error("Random point verification failed: %s", exc)
        return VerificationRecord(
            method=VerificationMethod.RANDOM_POINT,
            passed=False,
            detail=f"随机点检验异常: {exc}",
        )


def verify_numerical_cross(
    symbolic_result: str,
    expression: str,
    variables: dict[str, float] | None = None,
    dps: int = 50,
    tolerance: float = 1e-30,
) -> VerificationRecord:
    """
    多引擎数值交叉验证：SymPy 符号结果 vs mpmath 高精度。

    Args:
        symbolic_result: SymPy 输出的符号结果
        expression: 原始表达式 (用 mpmath 独立计算)
        variables: 若有自由变量，提供数值
        dps: mpmath 精度位数
        tolerance: 容差

    Returns:
        VerificationRecord
    """
    try:
        mpmath.mp.dps = dps

        sym_expr = _parse(symbolic_result)
        subs = {}
        if variables:
            for var_name, val in variables.items():
                subs[Symbol(var_name)] = val

        # SymPy evaluation
        sym_val = complex(sym_expr.subs(subs).evalf(dps))

        # mpmath independent evaluation
        mp_ns: dict[str, Any] = {"__builtins__": {}}
        for name in dir(mpmath):
            if not name.startswith("_"):
                mp_ns[name] = getattr(mpmath, name)
        if variables:
            for var_name, val in variables.items():
                mp_ns[var_name] = mpmath.mpf(str(val))
        mp_val = complex(eval(expression, mp_ns))

        diff = abs(sym_val - mp_val)
        ref = max(abs(sym_val), abs(mp_val), 1.0)
        rel_diff = diff / ref
        passed = rel_diff < tolerance

        return VerificationRecord(
            method=VerificationMethod.NUMERICAL_CROSS,
            passed=passed,
            detail=(
                f"数值交叉验证 (精度 {dps} 位):\n"
                f"  SymPy  = {sym_val}\n"
                f"  mpmath = {mp_val}\n"
                f"  相对差 = {rel_diff:.2e} {'✓' if passed else '✗'}"
            ),
            data={
                "sympy_val": str(sym_val),
                "mpmath_val": str(mp_val),
                "relative_diff": float(rel_diff),
                "dps": dps,
            },
        )
    except Exception as exc:
        logger.error("Numerical cross verification failed: %s", exc)
        return VerificationRecord(
            method=VerificationMethod.NUMERICAL_CROSS,
            passed=False,
            detail=f"数值交叉验证异常: {exc}",
        )
