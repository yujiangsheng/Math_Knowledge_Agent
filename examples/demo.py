"""
功能演示 (Demo) — 展示 Math Knowledge Agent 的核心能力

本脚本包含 8 个演示，覆盖系统的主要功能模块：

1. 方程求解 + 代入验证
2. 微积分 (不定积分 + 导数回检)
3. 组合概率 + 边界检查
4. 级数求和 + 数值交叉验证
5. 题型路由器 (Router) 演示
6. 质量审查器 (Critic) 演示
7. 矩阵运算 (特征值 + 行列式)
8. 高精度数值计算 (mpmath)

无需 LLM API Key，纯规则 + CAS + Verifier 模式运行。

运行方式::

    python examples/demo.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from math_agent.models.ir import IRPlan, IRStep, PrecisionType, ToolName
from math_agent.models.task import MathTask, TaskType
from math_agent.tools.executor import ToolExecutor
from math_agent.verifier.verifier import Verifier
from math_agent.verifier.substitution import verify_substitution
from math_agent.verifier.symbolic import verify_symbolic_equivalence
from math_agent.verifier.numerical import verify_random_points, verify_numerical_cross
from math_agent.verifier.bounds import verify_probability_bounds
from math_agent.agents.router import TaskRouter
from math_agent.agents.critic import Critic

console = Console()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def demo_separator(title: str) -> None:
    console.print(f"\n{'='*60}")
    console.print(Panel(f"[bold]{title}[/bold]", border_style="cyan"))


def demo_1_equation_solving():
    """Demo 1: 方程求解 + 代入验证"""
    demo_separator("Demo 1: 方程求解 — x² - 5x + 6 = 0")

    executor = ToolExecutor()
    verifier = Verifier()

    # 构建 IR 计划
    plan = IRPlan(
        problem="求解 x² - 5x + 6 = 0",
        task_type="equation_solving",
        variables={"x": "复数域"},
        steps=[
            IRStep(
                step_id=1,
                description="求解方程 x² - 5x + 6 = 0",
                tool=ToolName.SYMPY_SOLVE,
                expression="x**2 - 5*x + 6",
                assumptions={"var": "x"},
                expected_precision=PrecisionType.EXACT,
            ),
        ],
    )

    # 执行
    results = executor.execute_plan(plan.steps)
    console.print(f"  求解结果: [green]{results[0].output_raw}[/green]")

    # 代入验证
    v_record = verify_substitution(
        equation_expr="x**2 - 5*x + 6",
        solutions=results[0].output_raw,
        variable="x",
    )
    console.print(f"  验证: {'✅' if v_record.passed else '❌'}")
    console.print(f"  {v_record.detail}")


def demo_2_calculus():
    """Demo 2: 微积分 — 积分 + 求导回验"""
    demo_separator("Demo 2: 微积分 — ∫ x·sin(x) dx")

    executor = ToolExecutor()

    # 积分
    plan = IRPlan(
        problem="计算 ∫ x·sin(x) dx",
        task_type="calculus",
        variables={"x": "实数"},
        steps=[
            IRStep(
                step_id=1,
                description="计算不定积分 ∫ x·sin(x) dx",
                tool=ToolName.SYMPY_INTEGRATE,
                expression="x * sin(x)",
                assumptions={"var": "x"},
                expected_precision=PrecisionType.EXACT,
            ),
            IRStep(
                step_id=2,
                description="求导验证：对积分结果求导应得被积函数",
                tool=ToolName.SYMPY_DIFF,
                expression="",  # Will be filled from step 1
                assumptions={"var": "x"},
                depends_on=[1],
                expected_precision=PrecisionType.EXACT,
            ),
        ],
    )

    # Execute step 1
    result1 = executor.execute_step(plan.steps[0])
    console.print(f"  积分结果: [green]{result1.output_raw}[/green]")
    console.print(f"  LaTeX: {result1.output_latex}")

    # Execute step 2 with step 1 result
    plan.steps[1].expression = result1.output_raw
    result2 = executor.execute_step(plan.steps[1])
    console.print(f"  求导回验: [green]{result2.output_raw}[/green]")

    # Symbolic equivalence check
    v_record = verify_symbolic_equivalence("x * sin(x)", result2.output_raw)
    console.print(f"  等价验证: {'✅' if v_record.passed else '❌'} {v_record.detail}")


def demo_3_simplification():
    """Demo 3: 化简 + 随机点检验"""
    demo_separator("Demo 3: 化简 — sin²(x) + cos²(x)")

    executor = ToolExecutor()

    step = IRStep(
        step_id=1,
        description="化简 sin²(x) + cos²(x)",
        tool=ToolName.SYMPY_SIMPLIFY,
        expression="sin(x)**2 + cos(x)**2",
        expected_precision=PrecisionType.EXACT,
    )

    result = executor.execute_step(step)
    console.print(f"  化简结果: [green]{result.output_raw}[/green]")

    # Random point verification
    v_record = verify_random_points(
        expr1="sin(x)**2 + cos(x)**2",
        expr2=result.output_raw,
        n_points=20,
    )
    console.print(f"  随机点检验 (20点): {'✅' if v_record.passed else '❌'}")
    console.print(f"  {v_record.detail}")


def demo_4_numerical_cross():
    """Demo 4: 符号 vs 数值交叉验证"""
    demo_separator("Demo 4: 交叉验证 — ∫₀¹ e^(-x²) dx")

    executor = ToolExecutor()

    # Symbolic integration
    step1 = IRStep(
        step_id=1,
        description="符号积分 ∫₀¹ e^(-x²) dx",
        tool=ToolName.SYMPY_INTEGRATE,
        expression="exp(-x**2)",
        assumptions={"var": "x", "lower": "0", "upper": "1"},
        expected_precision=PrecisionType.EXACT,
    )
    result1 = executor.execute_step(step1)
    console.print(f"  符号结果: [green]{result1.output_raw}[/green]")

    # Numerical integration
    step2 = IRStep(
        step_id=2,
        description="数值积分 ∫₀¹ e^(-x²) dx (高精度)",
        tool=ToolName.NUMERICAL_NINTEGRATE,
        expression="exp(-x**2)",
        assumptions={"lower": 0, "upper": 1, "dps": 30},
        expected_precision=PrecisionType.APPROXIMATE,
    )
    result2 = executor.execute_step(step2)
    console.print(f"  数值结果: [yellow]{result2.output_raw}[/yellow]")

    # Cross verification
    if result1.success:
        v_record = verify_numerical_cross(
            symbolic_result=result1.output_raw,
            expression="exp(-x**2)",
            variables={"x": 0.5},  # spot check
            dps=30,
        )
        console.print(f"  交叉验证: {'✅' if v_record.passed else '❌'}")
        console.print(f"  {v_record.detail}")


def demo_5_matrix():
    """Demo 5: 矩阵运算"""
    demo_separator("Demo 5: 矩阵 — det([[1,2],[3,4]])")

    executor = ToolExecutor()

    step = IRStep(
        step_id=1,
        description="计算矩阵行列式",
        tool=ToolName.SYMPY_MATRIX,
        expression="Matrix([[1, 2], [3, 4]])",
        assumptions={"operation": "det"},
        expected_precision=PrecisionType.EXACT,
    )
    result = executor.execute_step(step)
    console.print(f"  行列式: [green]{result.output_raw}[/green]")

    # Eigenvalues
    step2 = IRStep(
        step_id=2,
        description="计算特征值",
        tool=ToolName.SYMPY_MATRIX,
        expression="Matrix([[1, 2], [3, 4]])",
        assumptions={"operation": "eigenvals"},
        expected_precision=PrecisionType.EXACT,
    )
    result2 = executor.execute_step(step2)
    console.print(f"  特征值: [green]{result2.output_raw}[/green]")


def demo_6_probability_bounds():
    """Demo 6: 概率边界检查"""
    demo_separator("Demo 6: 概率边界检查")

    # Valid probability
    v1 = verify_probability_bounds("1/3")
    console.print(f"  P = 1/3: {'✅' if v1.passed else '❌'} {v1.detail}")

    # Invalid probability
    v2 = verify_probability_bounds("3/2")
    console.print(f"  P = 3/2: {'✅' if v2.passed else '❌'} {v2.detail}")

    v3 = verify_probability_bounds("-0.1")
    console.print(f"  P = -0.1: {'✅' if v3.passed else '❌'} {v3.detail}")


def demo_7_task_router():
    """Demo 7: 题型自动路由"""
    demo_separator("Demo 7: 题型自动路由")

    router = TaskRouter()

    questions = [
        "求解方程 2x + 3 = 7",
        "计算 ∫ sin(x) dx",
        "证明 (a+b)² = a² + 2ab + b²",
        "从 10 个球中选 3 个的组合数",
        "抛硬币 3 次至少一次正面的概率",
        "求矩阵 [[1,0],[0,1]] 的特征值",
        "计算 100! 的末尾零的个数",
    ]

    for q in questions:
        task_type = router.classify(q)
        console.print(f"  [dim]{q}[/dim]")
        console.print(f"    → [bold cyan]{task_type.value}[/bold cyan]")


def demo_8_full_workflow():
    """Demo 8: 完整工作流（无 LLM）"""
    demo_separator("Demo 8: 完整工作流 — 求解 x³ - 6x² + 11x - 6 = 0")

    from math_agent.orchestrator import Orchestrator, OrchestratorConfig

    orchestrator = Orchestrator(
        llm_client=None,
        config=OrchestratorConfig(max_retries=2),
    )

    # The rule-based planner will use the question as expression directly
    # For demo, we manually create a task with proper expression
    from math_agent.models.ir import IRPlan, IRStep

    executor = ToolExecutor()
    verifier = Verifier()
    critic = Critic()

    # Plan
    plan = IRPlan(
        problem="求解 x³ - 6x² + 11x - 6 = 0",
        task_type="equation_solving",
        variables={"x": "复数域"},
        steps=[
            IRStep(
                step_id=1,
                description="因式分解",
                tool=ToolName.SYMPY_FACTOR,
                expression="x**3 - 6*x**2 + 11*x - 6",
                expected_precision=PrecisionType.EXACT,
            ),
            IRStep(
                step_id=2,
                description="求解方程",
                tool=ToolName.SYMPY_SOLVE,
                expression="x**3 - 6*x**2 + 11*x - 6",
                assumptions={"var": "x"},
                depends_on=[1],
                expected_precision=PrecisionType.EXACT,
            ),
        ],
    )

    console.print("  📋 执行计划:")
    console.print(f"     {plan.to_prompt_str()}")

    # Execute
    results = executor.execute_plan(plan.steps)
    for r in results:
        status = "✓" if r.success else "✗"
        console.print(f"  Step {r.step_id} [{r.tool_used}] {status}: {r.output_raw}")

    # Verify
    solve_result = results[1] if len(results) > 1 else results[0]
    v = verify_substitution(
        equation_expr="x**3 - 6*x**2 + 11*x - 6",
        solutions=solve_result.output_raw,
        variable="x",
    )
    console.print(f"\n  🔍 代入验证: {'✅' if v.passed else '❌'}")
    console.print(f"  {v.detail}")

    # Critic
    critic_result = critic.review(plan, results, [v])
    console.print(f"\n  🧐 Critic: {'✅ 通过' if not critic_result.needs_revision else '❌ 需修正'}")
    if critic_result.issues:
        for issue in critic_result.issues:
            console.print(f"     ⚠ {issue}")


def main():
    console.print(Panel(
        "[bold]Math Knowledge Agent — 功能演示[/bold]\n"
        "可验证 · 可追溯 · 可控的数学推理工作流",
        border_style="cyan",
    ))

    demo_1_equation_solving()
    demo_2_calculus()
    demo_3_simplification()
    demo_4_numerical_cross()
    demo_5_matrix()
    demo_6_probability_bounds()
    demo_7_task_router()
    demo_8_full_workflow()

    console.print(f"\n{'='*60}")
    console.print("[bold green]所有 Demo 完成！[/bold green]")


if __name__ == "__main__":
    main()
