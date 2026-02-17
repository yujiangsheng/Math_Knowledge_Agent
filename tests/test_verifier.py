"""Tests for the verification system."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from math_agent.verifier.substitution import verify_substitution
from math_agent.verifier.symbolic import verify_symbolic_equivalence
from math_agent.verifier.numerical import verify_random_points, verify_numerical_cross
from math_agent.verifier.bounds import verify_probability_bounds, verify_non_negative


class TestSubstitution:
    """Test substitution verification."""

    def test_quadratic_correct(self):
        record = verify_substitution(
            equation_expr="x**2 - 5*x + 6",
            solutions="[2, 3]",
            variable="x",
        )
        assert record.passed

    def test_quadratic_wrong(self):
        record = verify_substitution(
            equation_expr="x**2 - 5*x + 6",
            solutions="[1, 4]",
            variable="x",
        )
        assert not record.passed

    def test_single_solution(self):
        record = verify_substitution(
            equation_expr="x**2 - 4",
            solutions="[2, -2]",
            variable="x",
        )
        assert record.passed

    def test_cubic(self):
        record = verify_substitution(
            equation_expr="x**3 - 6*x**2 + 11*x - 6",
            solutions="[1, 2, 3]",
            variable="x",
        )
        assert record.passed


class TestSymbolicEquivalence:
    """Test symbolic equivalence verification."""

    def test_trig_identity(self):
        record = verify_symbolic_equivalence(
            "sin(x)**2 + cos(x)**2", "1"
        )
        assert record.passed

    def test_expansion(self):
        record = verify_symbolic_equivalence(
            "(x + 1)**2", "x**2 + 2*x + 1"
        )
        assert record.passed

    def test_not_equivalent(self):
        record = verify_symbolic_equivalence(
            "x**2", "x**3"
        )
        assert not record.passed

    def test_factored_form(self):
        record = verify_symbolic_equivalence(
            "x**2 - 1", "(x - 1)*(x + 1)"
        )
        assert record.passed


class TestRandomPoints:
    """Test random point verification."""

    def test_identity(self):
        record = verify_random_points(
            "sin(x)**2 + cos(x)**2", "1",
            n_points=20,
        )
        assert record.passed

    def test_not_equal(self):
        record = verify_random_points(
            "x**2", "x**3",
            n_points=20,
        )
        assert not record.passed

    def test_equivalent_expressions(self):
        record = verify_random_points(
            "(x+1)*(x-1)", "x**2 - 1",
            n_points=20,
        )
        assert record.passed


class TestNumericalCross:
    """Test numerical cross-verification."""

    def test_pi_value(self):
        record = verify_numerical_cross(
            symbolic_result="pi",
            expression="pi",
            dps=30,
        )
        assert record.passed


class TestBounds:
    """Test bounds checking."""

    def test_valid_probability(self):
        assert verify_probability_bounds("1/3").passed
        assert verify_probability_bounds("0").passed
        assert verify_probability_bounds("1").passed
        assert verify_probability_bounds("0.5").passed

    def test_invalid_probability(self):
        assert not verify_probability_bounds("3/2").passed
        assert not verify_probability_bounds("-0.1").passed

    def test_non_negative(self):
        assert verify_non_negative("4").passed
        assert verify_non_negative("0").passed
        assert not verify_non_negative("-1").passed
