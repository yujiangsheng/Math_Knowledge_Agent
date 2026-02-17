#!/usr/bin/env python3
"""
快速入门示例 (Quick Start)

本脚本演示 Math Knowledge Agent 的基本用法，
无需配置 LLM API，使用纯规则模式 + CAS 工具。

运行方式::

    python examples/quick_start.py
"""

import sys
from pathlib import Path

# 确保可以导入 math_agent
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from math_agent.orchestrator import Orchestrator, OrchestratorConfig
from math_agent.verifier.verifier import Verifier, VerificationConfig


def create_orchestrator() -> Orchestrator:
    """创建纯规则模式的编排器（无需 LLM）"""
    config = OrchestratorConfig(
        max_retries=3,
        max_steps=20,
        tool_timeout=30,
        enable_knowledge=False,   # 简化示例，不启用知识库
        enable_web_search=False,  # 简化示例，不启用搜索
    )
    return Orchestrator(llm_client=None, config=config)


def divider(title: str) -> None:
    """打印分隔线"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def show_result(result) -> None:
    """展示结果"""
    precision = "精确" if result.precision.value == "exact" else "近似"
    print(f"  答案: {result.answer}")
    print(f"  精度: {precision}")
    print(f"  置信度: {result.confidence:.0%}")
    print(f"  重试次数: {result.retries_used}")

    if result.verification_summary:
        print(f"\n  验证报告:")
        for v in result.verification_summary:
            status = "✅" if v.passed else "❌"
            print(f"    {status} [{v.method.value}] {v.detail}")

    if result.steps:
        print(f"\n  解题步骤 ({len(result.steps)} 步):")
        for step in result.steps:
            status = "✓" if step.success else "✗"
            print(f"    [{status}] 步骤 {step.step_id}: {step.tool_used}")
            if step.output_raw:
                output = step.output_raw[:80]
                print(f"        输出: {output}")


def main():
    print("=" * 60)
    print("  Math Knowledge Agent — 快速入门示例")
    print("  纯规则模式（无需 LLM API）")
    print("=" * 60)

    orch = create_orchestrator()

    # ── 示例 1: 方程求解 ────────────────────────────
    divider("示例 1: 一元二次方程求解")
    print("  问题: 求解方程 x**2 - 5*x + 6 = 0\n")
    result = orch.solve("solve(x**2 - 5*x + 6, x)")
    show_result(result)

    # ── 示例 2: 不定积分 ────────────────────────────
    divider("示例 2: 不定积分")
    print("  问题: 计算 ∫ x·sin(x) dx\n")
    result = orch.solve("integrate(x * sin(x), x)")
    show_result(result)

    # ── 示例 3: 求导 ────────────────────────────────
    divider("示例 3: 求导")
    print("  问题: 求 f(x) = x³·eˣ 的导数\n")
    result = orch.solve("diff(x**3 * exp(x), x)")
    show_result(result)

    # ── 示例 4: 极限 ────────────────────────────────
    divider("示例 4: 极限")
    print("  问题: 计算 lim(x→0) sin(x)/x\n")
    result = orch.solve("limit(sin(x)/x, x, 0)")
    show_result(result)

    # ── 示例 5: 矩阵运算 ────────────────────────────
    divider("示例 5: 矩阵行列式")
    print("  问题: 计算 [[1,2],[3,4]] 的行列式\n")
    result = orch.solve("det(Matrix([[1,2],[3,4]]))")
    show_result(result)

    # ── 示例 6: 组合计数 ────────────────────────────
    divider("示例 6: 组合计数")
    print("  问题: C(10, 3) = ?\n")
    result = orch.solve("binomial(10, 3)")
    show_result(result)

    # ── 导出示例 ────────────────────────────────────
    divider("导出示例")
    print("  将最后一个结果导出为 HTML...\n")

    from math_agent.export import export_html

    output_dir = Path(__file__).parent.parent / "output"
    output_dir.mkdir(exist_ok=True)
    out_path = export_html(result, str(output_dir / "quick_start.html"))
    print(f"  ✓ HTML 已导出: {out_path}")

    print(f"\n{'='*60}")
    print("  所有示例运行完成！")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
