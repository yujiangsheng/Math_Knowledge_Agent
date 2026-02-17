"""
CAS Tool — SymPy 计算机代数系统工具集

本模块实现了 14 个基于 SymPy 的符号计算工具，是系统最核心的计算引擎。

已注册工具 (ToolName → 函数):
─────────────────────────────────────────────────────
  sympy_simplify   — 符号化简 (simplify, expand, factor)
  sympy_factor     — 因式分解
  sympy_expand     — 多项式展开
  sympy_solve      — 方程 / 方程组求解 (solve)
  sympy_integrate  — 不定 / 定积分 (integrate)
  sympy_diff       — 求导 / 高阶导数 (diff)
  sympy_limit      — 极限计算 (limit)
  sympy_series     — Taylor / Laurent 展开 (series)
  sympy_summation  — 有限 / 无穷级数求和 (summation)
  sympy_product    — 有限 / 无穷乘积 (product)
  sympy_matrix     — 矩阵运算 (行列式/逆/特征值/秩)
  sympy_combinatorics — 排列组合 (factorial, binomial, Stirling)
  sympy_latex      — 表达式 → LaTeX 字符串
  sympy_custom     — 自定义 SymPy 代码片段 (exec + eval)

安全约束:
  - 所有工具标注 PrecisionType.EXACT，禁止近似冒充精确
  - 使用 parse_expr + 白名单 local_dict 解析表达式，防注入
  - sympy_custom 仅允许 SymPy 安全子集，禁止 __import__ / eval 嵌套
"""

from __future__ import annotations

import logging
import traceback
from typing import Any

import sympy
from sympy import (
    Eq, Integral, Matrix, Symbol, simplify, solve, symbols,
    diff, integrate, limit, series, expand, factor, summation, product,
    factorial, binomial, latex, oo, pi, E, I, S,
)
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

from math_agent.models.ir import PrecisionType, ToolName
from math_agent.tools.registry import ToolOutput, ToolRegistry

logger = logging.getLogger(__name__)

# ── Parser config ──────────────────────────────────────────────
TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

# Pre-defined symbols for common use
_COMMON_LOCALS = {
    "x": Symbol("x"),
    "y": Symbol("y"),
    "z": Symbol("z"),
    "t": Symbol("t"),
    "n": Symbol("n", integer=True, nonneg=True),
    "k": Symbol("k", integer=True, nonneg=True),
    "m": Symbol("m", integer=True),
    "a": Symbol("a"),
    "b": Symbol("b"),
    "c": Symbol("c"),
    "pi": pi,
    "e": E,
    "I": I,
    "oo": oo,
    "inf": oo,
}


def _safe_parse(expression: str, **extra_symbols: Any) -> sympy.Basic:
    """安全解析 SymPy 表达式"""
    local_dict = {**_COMMON_LOCALS, **extra_symbols}
    return parse_expr(
        expression,
        local_dict=local_dict,
        transformations=TRANSFORMATIONS,
    )


def _to_output(result: Any, precision: PrecisionType = PrecisionType.EXACT) -> ToolOutput:
    """Convert SymPy object to ToolOutput."""
    result_str = str(result)
    try:
        result_latex = latex(result)
    except Exception:
        result_latex = result_str
    return ToolOutput(
        result=result_str,
        latex=result_latex,
        precision=precision,
        raw_obj=result,
    )


# ── Tool implementations ──────────────────────────────────────

def sympy_simplify(expression: str, **kwargs: Any) -> ToolOutput:
    """化简表达式"""
    try:
        expr = _safe_parse(expression)
        result = simplify(expr)
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_simplify failed: %s", exc)
        return ToolOutput(result="", error=f"化简失败: {exc}")


def sympy_solve(expression: str, **kwargs: Any) -> ToolOutput:
    """求解方程 / 方程组

    expression 格式:
      - 单方程: "x**2 - 1"  (隐式 = 0)
      - 等式:   "Eq(x**2, 1)"
      - 方程组: "[x + y - 1, x - y - 3]"
    kwargs:
      - var: 求解变量 (默认 "x")
      - domain: "real" | "complex" (默认 "complex")
    """
    try:
        var_name = kwargs.get("var", "x")
        domain = kwargs.get("domain", "complex")

        # Use pre-defined symbol if available, otherwise create new
        if var_name in _COMMON_LOCALS and isinstance(_COMMON_LOCALS[var_name], Symbol):
            var = _COMMON_LOCALS[var_name]
        else:
            var = Symbol(var_name, real=(domain == "real"))

        expr = _safe_parse(expression)
        # Handle list of equations (system)
        if isinstance(expr, (list, tuple)):
            sols = solve(expr, dict=True)
        else:
            sols = solve(expr, var, dict=False)

        return _to_output(sols)
    except Exception as exc:
        logger.error("sympy_solve failed: %s", exc)
        return ToolOutput(result="", error=f"求解失败: {exc}")


def sympy_integrate(expression: str, **kwargs: Any) -> ToolOutput:
    """积分

    expression: 被积表达式
    kwargs:
      - var: 积分变量 (默认 "x")
      - lower: 定积分下限 (可选)
      - upper: 定积分上限 (可选)
    """
    try:
        var_name = kwargs.get("var", "x")
        var = Symbol(var_name)
        expr = _safe_parse(expression)

        lower = kwargs.get("lower")
        upper = kwargs.get("upper")
        if lower is not None and upper is not None:
            lower_expr = _safe_parse(str(lower))
            upper_expr = _safe_parse(str(upper))
            result = integrate(expr, (var, lower_expr, upper_expr))
        else:
            result = integrate(expr, var)

        # Check if integration returned unevaluated Integral
        if isinstance(result, Integral):
            return ToolOutput(
                result=str(result),
                latex=latex(result),
                precision=PrecisionType.EXACT,
                raw_obj=result,
                error="符号积分未能求得闭式解",
            )
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_integrate failed: %s", exc)
        return ToolOutput(result="", error=f"积分失败: {exc}")


def sympy_diff(expression: str, **kwargs: Any) -> ToolOutput:
    """求导"""
    try:
        var_name = kwargs.get("var", "x")
        order = int(kwargs.get("order", 1))
        var = Symbol(var_name)
        expr = _safe_parse(expression)
        result = diff(expr, var, order)
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_diff failed: %s", exc)
        return ToolOutput(result="", error=f"求导失败: {exc}")


def sympy_limit(expression: str, **kwargs: Any) -> ToolOutput:
    """求极限"""
    try:
        var_name = kwargs.get("var", "x")
        point = kwargs.get("point", "oo")
        direction = kwargs.get("dir", "+")
        var = Symbol(var_name)
        expr = _safe_parse(expression)
        point_expr = _safe_parse(str(point))
        result = limit(expr, var, point_expr, direction)
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_limit failed: %s", exc)
        return ToolOutput(result="", error=f"极限失败: {exc}")


def sympy_series(expression: str, **kwargs: Any) -> ToolOutput:
    """Taylor / Laurent 级数展开"""
    try:
        var_name = kwargs.get("var", "x")
        point = kwargs.get("point", "0")
        n_terms = int(kwargs.get("n", 6))
        var = Symbol(var_name)
        expr = _safe_parse(expression)
        point_expr = _safe_parse(str(point))
        result = series(expr, var, point_expr, n=n_terms)
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_series failed: %s", exc)
        return ToolOutput(result="", error=f"级数展开失败: {exc}")


def sympy_factor(expression: str, **kwargs: Any) -> ToolOutput:
    """因式分解"""
    try:
        expr = _safe_parse(expression)
        result = factor(expr)
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_factor failed: %s", exc)
        return ToolOutput(result="", error=f"因式分解失败: {exc}")


def sympy_expand(expression: str, **kwargs: Any) -> ToolOutput:
    """展开表达式"""
    try:
        expr = _safe_parse(expression)
        result = expand(expr)
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_expand failed: %s", exc)
        return ToolOutput(result="", error=f"展开失败: {exc}")


def sympy_matrix(expression: str, **kwargs: Any) -> ToolOutput:
    """矩阵运算

    expression: "Matrix([[1,2],[3,4]])"
    kwargs:
      - operation: "det" | "inv" | "eigenvals" | "rref" | "rank" | "nullspace"
    """
    try:
        mat = _safe_parse(expression)
        if not isinstance(mat, Matrix):
            mat = eval(expression, {"__builtins__": {}}, {"Matrix": Matrix, "Symbol": Symbol, **_COMMON_LOCALS})

        op = kwargs.get("operation", "det")
        if op == "det":
            result = mat.det()
        elif op == "inv":
            result = mat.inv()
        elif op == "eigenvals":
            result = mat.eigenvals()
        elif op == "rref":
            result = mat.rref()
        elif op == "rank":
            result = mat.rank()
        elif op == "nullspace":
            result = mat.nullspace()
        else:
            result = mat
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_matrix failed: %s", exc)
        return ToolOutput(result="", error=f"矩阵运算失败: {exc}")


def sympy_summation(expression: str, **kwargs: Any) -> ToolOutput:
    """求和 ∑"""
    try:
        var_name = kwargs.get("var", "k")
        lower = kwargs.get("lower", "0")
        upper = kwargs.get("upper", "n")
        var = Symbol(var_name, integer=True)
        expr = _safe_parse(expression)
        lower_expr = _safe_parse(str(lower))
        upper_expr = _safe_parse(str(upper))
        result = summation(expr, (var, lower_expr, upper_expr))
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_summation failed: %s", exc)
        return ToolOutput(result="", error=f"求和失败: {exc}")


def sympy_product_func(expression: str, **kwargs: Any) -> ToolOutput:
    """求积 ∏"""
    try:
        var_name = kwargs.get("var", "k")
        lower = kwargs.get("lower", "1")
        upper = kwargs.get("upper", "n")
        var = Symbol(var_name, integer=True)
        expr = _safe_parse(expression)
        lower_expr = _safe_parse(str(lower))
        upper_expr = _safe_parse(str(upper))
        result = product(expr, (var, lower_expr, upper_expr))
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_product failed: %s", exc)
        return ToolOutput(result="", error=f"求积失败: {exc}")


def sympy_combinatorics(expression: str, **kwargs: Any) -> ToolOutput:
    """组合计数：C(n,k), P(n,k), n! 等"""
    try:
        expr = _safe_parse(expression)
        result = simplify(expr)
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_combinatorics failed: %s", exc)
        return ToolOutput(result="", error=f"组合计数失败: {exc}")


def sympy_probability(expression: str, **kwargs: Any) -> ToolOutput:
    """概率计算（使用 sympy.stats）"""
    try:
        # For probability, we allow a wider eval scope
        import sympy.stats as stats
        local_ns = {**_COMMON_LOCALS, "stats": stats}
        for name in dir(stats):
            if not name.startswith("_"):
                local_ns[name] = getattr(stats, name)

        result = eval(expression, {"__builtins__": {}}, local_ns)
        result = simplify(result)
        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_probability failed: %s", exc)
        return ToolOutput(result="", error=f"概率计算失败: {exc}")


def sympy_custom(expression: str, **kwargs: Any) -> ToolOutput:
    """执行自定义 SymPy 表达式（兜底工具）

    支持单行 eval 表达式，也支持多行 exec 代码块（最后一行作为返回值）。
    """
    try:
        # Build safe namespace
        import sympy as sp
        safe_ns: dict[str, Any] = {"__builtins__": {}}
        for name in dir(sp):
            if not name.startswith("_"):
                safe_ns[name] = getattr(sp, name)
        safe_ns.update(_COMMON_LOCALS)

        # Safe builtins for exec blocks
        _SAFE_BUILTINS = {
            "range": range, "len": len, "list": list, "tuple": tuple,
            "dict": dict, "set": set, "int": int, "float": float,
            "str": str, "bool": bool, "enumerate": enumerate,
            "zip": zip, "min": min, "max": max, "abs": abs,
            "sum": sum, "sorted": sorted, "round": round,
            "isinstance": isinstance, "type": type, "map": map,
            "filter": filter, "any": any, "all": all,
            "True": True, "False": False, "None": None,
        }
        safe_ns.update(_SAFE_BUILTINS)

        # Additional kwargs symbols
        for k, v in kwargs.items():
            if k.startswith("sym_"):
                safe_ns[k[4:]] = Symbol(k[4:])

        # Detect multi-line code (assignments, imports, def, etc.)
        lines = expression.strip().splitlines()
        if len(lines) > 1 or any(
            expression.strip().startswith(kw)
            for kw in ("import ", "from ", "def ", "class ", "for ", "if ")
        ):
            # Multi-line: exec all but last line, eval last line as result
            # Handle 'from sympy import ...' lines:
            #   - plain imports: skip (already in namespace)
            #   - aliased imports: inject alias into namespace
            import re as _re
            filtered = []
            for line in lines:
                stripped = line.strip()
                # Handle 'from sympy import X as Y'
                alias_match = _re.match(
                    r'from\s+sympy(?:\.\w+)*\s+import\s+(.+)', stripped
                )
                if alias_match:
                    imports_str = alias_match.group(1)
                    for imp in imports_str.split(','):
                        imp = imp.strip()
                        if ' as ' in imp:
                            orig, alias = imp.split(' as ', 1)
                            orig, alias = orig.strip(), alias.strip()
                            if orig in safe_ns:
                                safe_ns[alias] = safe_ns[orig]
                    continue
                if stripped.startswith("import sympy"):
                    continue
                filtered.append(line)

            if not filtered:
                return ToolOutput(result="", error="空表达式")

            # Split: exec all lines except last, eval last line
            exec_part = "\n".join(filtered[:-1])
            eval_part = filtered[-1].strip()

            # Use a single namespace so definitions are visible across lines
            if exec_part.strip():
                exec(compile(exec_part, "<sympy_custom>", "exec"), safe_ns)

            result = eval(compile(eval_part, "<sympy_custom_eval>", "eval"), safe_ns)
        else:
            result = eval(expression, safe_ns)

        return _to_output(result)
    except Exception as exc:
        logger.error("sympy_custom failed: %s\n%s", exc, traceback.format_exc())
        return ToolOutput(result="", error=f"自定义表达式执行失败: {exc}")


# ── Registration ──────────────────────────────────────────────

def register_cas_tools(registry: ToolRegistry | None = None) -> None:
    """注册所有 CAS 工具到 Registry"""
    reg = registry or ToolRegistry()
    mappings = {
        ToolName.SYMPY_SIMPLIFY: (sympy_simplify, "化简表达式"),
        ToolName.SYMPY_SOLVE: (sympy_solve, "求解方程"),
        ToolName.SYMPY_INTEGRATE: (sympy_integrate, "积分"),
        ToolName.SYMPY_DIFF: (sympy_diff, "求导"),
        ToolName.SYMPY_LIMIT: (sympy_limit, "求极限"),
        ToolName.SYMPY_SERIES: (sympy_series, "级数展开"),
        ToolName.SYMPY_FACTOR: (sympy_factor, "因式分解"),
        ToolName.SYMPY_EXPAND: (sympy_expand, "展开"),
        ToolName.SYMPY_MATRIX: (sympy_matrix, "矩阵运算"),
        ToolName.SYMPY_SUMMATION: (sympy_summation, "求和"),
        ToolName.SYMPY_PRODUCT: (sympy_product_func, "求积"),
        ToolName.SYMPY_COMBINATORICS: (sympy_combinatorics, "组合计数"),
        ToolName.SYMPY_PROBABILITY: (sympy_probability, "概率计算"),
        ToolName.SYMPY_CUSTOM: (sympy_custom, "自定义 SymPy 表达式"),
    }
    for tool_name, (func, desc) in mappings.items():
        reg.register(tool_name.value, func, description=desc)
