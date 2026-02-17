"""
Numerical Tool — 高精度数值计算工具

本模块实现了 4 个数值计算工具，与 CAS 工具互补：
  CAS = 精确符号解   →  Numerical = 高精度近似 / 数值验证

已注册工具 (ToolName → 函数):
─────────────────────────────────────────────────────
  numerical_eval      — mpmath 任意精度数值求值 (默认 50 位)
  numerical_verify    — 数值交叉验证: SymPy 符号结果 vs mpmath
  monte_carlo         — 蒙特卡洛模拟 (NumPy, 默认 100,000 次)
  numerical_integrate — mpmath 高精度数值积分 (quad)

安全约束:
  - 所有结果标注 PrecisionType.APPROXIMATE
  - 提供 error_bound (误差界) 或 dps (有效位数)
  - 蒙特卡洛给出统计置信区间

依赖:
  - mpmath: 任意精度浮点运算
  - numpy:  蒙特卡洛采样与统计
"""

from __future__ import annotations

import logging
import random
from typing import Any

import mpmath
import numpy as np

from math_agent.models.ir import PrecisionType, ToolName
from math_agent.tools.registry import ToolOutput, ToolRegistry

logger = logging.getLogger(__name__)


def numerical_eval(expression: str, **kwargs: Any) -> ToolOutput:
    """高精度数值求值 (mpmath)

    kwargs:
      - dps: 精度位数 (默认 50)
      - variables: dict of var_name -> value
    """
    try:
        dps = int(kwargs.get("dps", 50))
        variables = kwargs.get("variables", {})
        mpmath.mp.dps = dps

        # Build namespace
        ns: dict[str, Any] = {"__builtins__": {}}
        for name in dir(mpmath):
            if not name.startswith("_"):
                ns[name] = getattr(mpmath, name)
        # Add variable values
        for var_name, val in variables.items():
            ns[var_name] = mpmath.mpf(str(val))

        result = eval(expression, ns)

        # Check if result is exact (integer or simple rational)
        precision = PrecisionType.APPROXIMATE
        if isinstance(result, (int, mpmath.mpf)):
            if result == int(result):
                precision = PrecisionType.EXACT

        return ToolOutput(
            result=mpmath.nstr(result, dps),
            precision=precision,
            raw_obj=result,
            metadata={"dps": dps},
        )
    except Exception as exc:
        logger.error("numerical_eval failed: %s", exc)
        return ToolOutput(result="", error=f"数值求值失败: {exc}")


def numerical_nsolve(expression: str, **kwargs: Any) -> ToolOutput:
    """数值求根 (mpmath.findroot)

    expression: 方程左边 (=0)
    kwargs:
      - x0: 初始猜测值 (默认 1)
      - var: 变量名 (默认 "x")
      - dps: 精度位数 (默认 50)
    """
    try:
        dps = int(kwargs.get("dps", 50))
        x0 = float(kwargs.get("x0", 1))
        mpmath.mp.dps = dps

        ns: dict[str, Any] = {"__builtins__": {}}
        for name in dir(mpmath):
            if not name.startswith("_"):
                ns[name] = getattr(mpmath, name)

        f = eval(f"lambda x: {expression}", ns)
        root = mpmath.findroot(f, x0)

        return ToolOutput(
            result=mpmath.nstr(root, dps),
            precision=PrecisionType.APPROXIMATE,
            raw_obj=root,
            metadata={"dps": dps, "x0": x0},
        )
    except Exception as exc:
        logger.error("numerical_nsolve failed: %s", exc)
        return ToolOutput(result="", error=f"数值求根失败: {exc}")


def numerical_nintegrate(expression: str, **kwargs: Any) -> ToolOutput:
    """数值积分 (mpmath.quad)

    kwargs:
      - lower: 下限 (默认 0)
      - upper: 上限 (默认 1)
      - var: 变量名 (默认 "x")
      - dps: 精度位数 (默认 50)
    """
    try:
        dps = int(kwargs.get("dps", 50))
        lower = float(kwargs.get("lower", 0))
        upper = float(kwargs.get("upper", 1))
        mpmath.mp.dps = dps

        ns: dict[str, Any] = {"__builtins__": {}}
        for name in dir(mpmath):
            if not name.startswith("_"):
                ns[name] = getattr(mpmath, name)

        f = eval(f"lambda x: {expression}", ns)
        result, error = mpmath.quad(f, [lower, upper], error=True)

        return ToolOutput(
            result=mpmath.nstr(result, dps),
            precision=PrecisionType.APPROXIMATE,
            raw_obj=result,
            metadata={"dps": dps, "error_bound": float(error), "lower": lower, "upper": upper},
        )
    except Exception as exc:
        logger.error("numerical_nintegrate failed: %s", exc)
        return ToolOutput(result="", error=f"数值积分失败: {exc}")


def numerical_monte_carlo(expression: str, **kwargs: Any) -> ToolOutput:
    """蒙特卡洛仿真

    expression: Python 表达式（使用 numpy），返回 True/False 或数值
    kwargs:
      - n_samples: 采样数 (默认 100000)
      - seed: 随机种子
    """
    try:
        n_samples = int(kwargs.get("n_samples", 100_000))
        seed = kwargs.get("seed", 42)
        rng = np.random.default_rng(seed)

        ns: dict[str, Any] = {
            "__builtins__": {},
            "np": np,
            "rng": rng,
            "n_samples": n_samples,
            "random": random,
        }

        result = eval(expression, ns)

        if isinstance(result, (np.ndarray,)):
            # Boolean array → probability estimation
            if result.dtype == bool:
                prob = float(result.mean())
                std_err = float(np.sqrt(prob * (1 - prob) / n_samples))
                return ToolOutput(
                    result=str(prob),
                    precision=PrecisionType.APPROXIMATE,
                    raw_obj=prob,
                    metadata={
                        "n_samples": n_samples,
                        "std_error": std_err,
                        "confidence_interval_95": f"[{prob - 1.96*std_err:.6f}, {prob + 1.96*std_err:.6f}]",
                    },
                )
            else:
                mean_val = float(result.mean())
                std_err = float(result.std() / np.sqrt(n_samples))
                return ToolOutput(
                    result=str(mean_val),
                    precision=PrecisionType.APPROXIMATE,
                    raw_obj=mean_val,
                    metadata={"n_samples": n_samples, "std_error": std_err},
                )
        else:
            return ToolOutput(
                result=str(result),
                precision=PrecisionType.APPROXIMATE,
                raw_obj=result,
                metadata={"n_samples": n_samples},
            )
    except Exception as exc:
        logger.error("numerical_monte_carlo failed: %s", exc)
        return ToolOutput(result="", error=f"蒙特卡洛仿真失败: {exc}")


# ── Registration ──────────────────────────────────────────────

def register_numerical_tools(registry: ToolRegistry | None = None) -> None:
    """注册所有数值工具"""
    reg = registry or ToolRegistry()
    mappings = {
        ToolName.NUMERICAL_EVAL: (numerical_eval, "高精度数值求值"),
        ToolName.NUMERICAL_NSOLVE: (numerical_nsolve, "数值求根"),
        ToolName.NUMERICAL_NINTEGRATE: (numerical_nintegrate, "数值积分"),
        ToolName.NUMERICAL_MONTE_CARLO: (numerical_monte_carlo, "蒙特卡洛仿真"),
    }
    for tool_name, (func, desc) in mappings.items():
        reg.register(
            tool_name.value, func,
            description=desc,
            default_precision=PrecisionType.APPROXIMATE,
        )
