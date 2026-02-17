"""Tests for the orchestrator and agents."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from math_agent.agents.router import TaskRouter
from math_agent.models.task import TaskType
from math_agent.tools.registry import ToolRegistry


@pytest.fixture(autouse=True)
def reset_registry():
    reg = ToolRegistry()
    reg.reset()
    yield
    reg.reset()


class TestTaskRouter:
    """Test task type routing."""

    def setup_method(self):
        self.router = TaskRouter()

    def test_equation(self):
        assert self.router.classify("求解方程 x^2 = 4") == TaskType.EQUATION_SOLVING

    def test_calculus_integral(self):
        assert self.router.classify("计算积分 ∫ x dx") == TaskType.CALCULUS

    def test_calculus_derivative(self):
        assert self.router.classify("求 f(x) = x^2 的导数") == TaskType.CALCULUS

    def test_calculus_limit(self):
        assert self.router.classify("求极限 lim x→0 sin(x)/x") == TaskType.CALCULUS

    def test_probability(self):
        assert self.router.classify("抛硬币正面朝上的概率") == TaskType.PROBABILITY

    def test_matrix(self):
        assert self.router.classify("求矩阵 A 的行列式") == TaskType.LINEAR_ALGEBRA

    def test_combinatorics(self):
        assert self.router.classify("从5个中选3个的组合数") == TaskType.COMBINATORICS

    def test_simplify(self):
        assert self.router.classify("化简 sin²x + cos²x") == TaskType.CALCULATION

    def test_general(self):
        assert self.router.classify("这是什么") == TaskType.GENERAL

    def test_route_creates_task(self):
        task = self.router.route("求解 x = 1")
        assert task.task_type == TaskType.EQUATION_SOLVING
        assert task.question == "求解 x = 1"
