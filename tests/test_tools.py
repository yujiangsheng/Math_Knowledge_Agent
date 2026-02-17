"""Tests for math agent tools."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from math_agent.models.ir import IRStep, PrecisionType, ToolName
from math_agent.tools.executor import ToolExecutor
from math_agent.tools.registry import ToolRegistry


@pytest.fixture(autouse=True)
def reset_registry():
    """Reset singleton registry between tests."""
    reg = ToolRegistry()
    reg.reset()
    yield
    reg.reset()


class TestCASTools:
    """Test SymPy CAS tools."""

    def setup_method(self):
        self.executor = ToolExecutor()

    def test_simplify(self):
        step = IRStep(
            step_id=1, description="化简",
            tool=ToolName.SYMPY_SIMPLIFY,
            expression="sin(x)**2 + cos(x)**2",
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert result.output_raw == "1"

    def test_solve_quadratic(self):
        step = IRStep(
            step_id=1, description="求解",
            tool=ToolName.SYMPY_SOLVE,
            expression="x**2 - 5*x + 6",
            assumptions={"var": "x"},
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert "2" in result.output_raw
        assert "3" in result.output_raw

    def test_integrate(self):
        step = IRStep(
            step_id=1, description="积分",
            tool=ToolName.SYMPY_INTEGRATE,
            expression="x**2",
            assumptions={"var": "x"},
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert "x**3" in result.output_raw

    def test_definite_integrate(self):
        step = IRStep(
            step_id=1, description="定积分",
            tool=ToolName.SYMPY_INTEGRATE,
            expression="x**2",
            assumptions={"var": "x", "lower": "0", "upper": "1"},
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert "1/3" in result.output_raw

    def test_diff(self):
        step = IRStep(
            step_id=1, description="求导",
            tool=ToolName.SYMPY_DIFF,
            expression="x**3 + 2*x",
            assumptions={"var": "x"},
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert "3*x**2" in result.output_raw

    def test_limit(self):
        step = IRStep(
            step_id=1, description="极限",
            tool=ToolName.SYMPY_LIMIT,
            expression="sin(x)/x",
            assumptions={"var": "x", "point": "0"},
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert result.output_raw == "1"

    def test_factor(self):
        step = IRStep(
            step_id=1, description="因式分解",
            tool=ToolName.SYMPY_FACTOR,
            expression="x**2 - 1",
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert "x - 1" in result.output_raw
        assert "x + 1" in result.output_raw

    def test_expand(self):
        step = IRStep(
            step_id=1, description="展开",
            tool=ToolName.SYMPY_EXPAND,
            expression="(x + 1)**3",
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert "x**3" in result.output_raw

    def test_matrix_det(self):
        step = IRStep(
            step_id=1, description="行列式",
            tool=ToolName.SYMPY_MATRIX,
            expression="Matrix([[1, 2], [3, 4]])",
            assumptions={"operation": "det"},
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert result.output_raw == "-2"

    def test_summation(self):
        step = IRStep(
            step_id=1, description="求和",
            tool=ToolName.SYMPY_SUMMATION,
            expression="k",
            assumptions={"var": "k", "lower": "1", "upper": "n"},
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert "n" in result.output_raw


class TestNumericalTools:
    """Test numerical tools."""

    def setup_method(self):
        self.executor = ToolExecutor()

    def test_numerical_eval(self):
        step = IRStep(
            step_id=1, description="数值求值",
            tool=ToolName.NUMERICAL_EVAL,
            expression="pi",
            assumptions={"dps": 20},
            expected_precision=PrecisionType.APPROXIMATE,
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert result.output_raw.startswith("3.14159")

    def test_numerical_nintegrate(self):
        step = IRStep(
            step_id=1, description="数值积分",
            tool=ToolName.NUMERICAL_NINTEGRATE,
            expression="exp(-x**2)",
            assumptions={"lower": 0, "upper": 1, "dps": 15},
            expected_precision=PrecisionType.APPROXIMATE,
        )
        result = self.executor.execute_step(step)
        assert result.success
        assert result.output_raw.startswith("0.746")


class TestExecutor:
    """Test ToolExecutor plan execution."""

    def setup_method(self):
        self.executor = ToolExecutor()

    def test_execute_plan_with_dependencies(self):
        steps = [
            IRStep(
                step_id=1, description="因式分解",
                tool=ToolName.SYMPY_FACTOR,
                expression="x**2 - 1",
            ),
            IRStep(
                step_id=2, description="求解",
                tool=ToolName.SYMPY_SOLVE,
                expression="x**2 - 1",
                assumptions={"var": "x"},
                depends_on=[1],
            ),
        ]
        results = self.executor.execute_plan(steps)
        assert len(results) == 2
        assert all(r.success for r in results)

    def test_invalid_tool(self):
        step = IRStep(
            step_id=1, description="invalid",
            tool=ToolName.SYMPY_SIMPLIFY,
            expression="invalid!!!syntax",
        )
        result = self.executor.execute_step(step)
        # May succeed or fail depending on parser, but shouldn't crash
        assert isinstance(result.output_raw, str) or result.error is not None
