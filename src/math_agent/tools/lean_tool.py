"""
Lean Prover Tool — 形式化证明工具

核心能力:
  - 调用本地 Lean 4 (或 Lean 3) 进行形式化证明
  - 将 SymPy 表达式自动翻译为 Lean 语法
  - 验证定理/命题的正式证明
  - 与 Mathlib 数学库集成

技能描述:
─────────────────────────────────────────────
名称: LeanTool (形式化证明工具)
角色: 定理证明与形式化验证
核心能力:
  1. Lean 4 交互   — 调用本地 lake/lean 命令执行 Lean 代码
  2. 表达式翻译     — SymPy → Lean 表达式的自动转换
  3. 证明验证       — 提交 Lean 代码并检查编译通过
  4. 错误诊断       — 解析 Lean 错误信息并给出修正建议
交互方式:
  Verifier → lean_verify() 形式化验证
  Planner → lean_check() 定理检查
局限:
  - 需要本地安装 Lean 4 + Mathlib
  - 复杂非线性定理可能超时
  - 自动翻译覆盖面有限，复杂结构可能需手动
─────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from math_agent.models.ir import PrecisionType
from math_agent.tools.registry import ToolOutput, ToolRegistry

logger = logging.getLogger(__name__)


# ── Lean 环境检测 ──────────────────────────────────────

def _find_lean_executable() -> str | None:
    """查找 Lean 可执行文件"""
    # 优先从环境变量
    lean_path = os.environ.get("LEAN_PATH", "")
    if lean_path and os.path.isfile(lean_path):
        return lean_path

    # 常见安装路径
    candidates = ["lean", "lean4"]
    for cmd in candidates:
        try:
            result = subprocess.run(
                [cmd, "--version"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                return cmd
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return None


def _find_lake_executable() -> str | None:
    """查找 Lake 构建工具"""
    candidates = ["lake"]
    for cmd in candidates:
        try:
            result = subprocess.run(
                [cmd, "--version"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                return cmd
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return None


_LEAN_CMD = _find_lean_executable()
_LAKE_CMD = _find_lake_executable()


def is_lean_available() -> bool:
    """检查 Lean 是否可用"""
    return _LEAN_CMD is not None


# ── SymPy → Lean 翻译 ──────────────────────────────────

_SYMPY_TO_LEAN_MAP = {
    "**": "^",
    "sqrt": "Real.sqrt",
    "sin": "Real.sin",
    "cos": "Real.cos",
    "tan": "Real.tan",
    "log": "Real.log",
    "exp": "Real.exp",
    "pi": "Real.pi",
    "oo": "⊤",  # infinity
    "Rational": "/",
    "True": "True",
    "False": "False",
}


def sympy_to_lean(expr: str) -> str:
    """
    将 SymPy 表达式转换为 Lean 4 语法 (尽力转换)

    Args:
        expr: SymPy 格式的表达式字符串

    Returns:
        Lean 4 格式的表达式字符串
    """
    result = expr
    for sym, lean in _SYMPY_TO_LEAN_MAP.items():
        result = result.replace(sym, lean)
    return result


def build_lean_theorem(
    name: str,
    statement: str,
    proof_hint: str = "sorry",
) -> str:
    """构建 Lean 4 定理代码"""
    return f"""import Mathlib

theorem {name} : {statement} := by
  {proof_hint}
"""


def build_lean_check(expression: str, expected: str) -> str:
    """构建 Lean 4 检查代码（#check / #eval）"""
    return f"""import Mathlib

#check ({expression})
#eval ({expected})
"""


# ── Lean 执行 ──────────────────────────────────────

def run_lean_code(
    code: str,
    timeout: float = 60.0,
    project_dir: str | None = None,
) -> dict[str, Any]:
    """
    执行 Lean 4 代码

    Args:
        code: Lean 4 源代码
        timeout: 超时秒数
        project_dir: Lean 项目目录（含 lakefile.lean）

    Returns:
        {"success": bool, "stdout": str, "stderr": str, "elapsed": float}
    """
    if not _LEAN_CMD:
        return {
            "success": False,
            "stdout": "",
            "stderr": "Lean 未安装。请安装 Lean 4: https://leanprover.github.io/lean4/doc/setup.html",
            "elapsed": 0.0,
        }

    start = time.time()

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".lean", delete=False, encoding="utf-8",
        ) as f:
            f.write(code)
            lean_file = f.name

        # 如果有项目目录，使用 lake
        if project_dir and _LAKE_CMD:
            cmd = [_LAKE_CMD, "env", _LEAN_CMD, lean_file]
            cwd = project_dir
        else:
            cmd = [_LEAN_CMD, lean_file]
            cwd = None

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )

        elapsed = time.time() - start

        return {
            "success": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "elapsed": elapsed,
        }

    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Lean 执行超时 ({timeout}s)",
            "elapsed": timeout,
        }
    except Exception as exc:
        return {
            "success": False,
            "stdout": "",
            "stderr": str(exc),
            "elapsed": time.time() - start,
        }
    finally:
        try:
            os.unlink(lean_file)
        except Exception:
            pass


# ── 工具函数 ──────────────────────────────────────

def lean_verify(expression: str, **kwargs: Any) -> ToolOutput:
    """
    使用 Lean 4 验证数学命题

    expression: 要验证的命题（SymPy 或 Lean 格式）
    kwargs:
      - proof: Lean 证明代码
      - theorem_name: 定理名称
      - lean_statement: 直接的 Lean 语句
      - project_dir: Lean 项目目录
    """
    proof = kwargs.get("proof", "sorry")
    theorem_name = kwargs.get("theorem_name", "auto_theorem")
    lean_statement = kwargs.get("lean_statement", "")
    project_dir = kwargs.get("project_dir")

    if not lean_statement:
        # 尝试从 SymPy 表达式转换
        lean_statement = sympy_to_lean(expression)

    code = build_lean_theorem(theorem_name, lean_statement, proof)

    result = run_lean_code(code, project_dir=project_dir)

    if result["success"]:
        return ToolOutput(
            result=f"Lean 验证通过: {lean_statement}",
            latex="",
            precision=PrecisionType.EXACT,
            raw_obj=result,
            metadata={"lean_code": code, "elapsed": result["elapsed"]},
        )
    else:
        error_msg = result["stderr"][:500] if result["stderr"] else "Unknown error"
        return ToolOutput(
            result="",
            error=f"Lean 验证失败: {error_msg}",
            metadata={"lean_code": code, "stderr": result["stderr"]},
        )


def lean_check(expression: str, **kwargs: Any) -> ToolOutput:
    """
    使用 Lean 4 检查表达式类型

    expression: Lean 表达式
    """
    code = f"#check ({expression})"
    result = run_lean_code(code, project_dir=kwargs.get("project_dir"))

    if result["success"]:
        return ToolOutput(
            result=result["stdout"].strip(),
            precision=PrecisionType.EXACT,
            raw_obj=result,
        )
    else:
        return ToolOutput(
            result="",
            error=f"Lean check 失败: {result['stderr'][:300]}",
        )


# ── 注册 ──────────────────────────────────────

def register_lean_tools(registry: ToolRegistry) -> None:
    """注册 Lean 相关工具"""
    registry.register(
        name="lean_verify",
        func=lean_verify,
        description="使用 Lean 4 形式化验证数学命题 (需要本地安装 Lean)",
        default_precision=PrecisionType.EXACT,
    )
    registry.register(
        name="lean_check",
        func=lean_check,
        description="使用 Lean 4 检查表达式类型",
        default_precision=PrecisionType.EXACT,
    )
    logger.info(
        "Lean tools registered (lean available: %s)", is_lean_available()
    )
