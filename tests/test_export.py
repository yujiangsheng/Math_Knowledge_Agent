"""Tests for HTML / LaTeX / PDF export."""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from math_agent.models.ir import PrecisionType
from math_agent.models.result import (
    FinalResult,
    StepResult,
    VerificationMethod,
    VerificationRecord,
)
from math_agent.export.html_exporter import (
    _escape,
    _math_display,
    _render_steps,
    _render_verification,
    render_html,
    export_html,
)
from math_agent.export.latex_exporter import (
    _tex_escape,
    _math_tex,
    _math_display_tex,
    _render_steps_tex,
    _render_verification_tex,
    render_latex,
    export_latex,
    _find_latex_compiler,
    compile_pdf,
    export_pdf,
)


# ── Fixtures ──────────────────────────────────────────────

@pytest.fixture
def sample_result() -> FinalResult:
    """Full FinalResult with steps and verification."""
    return FinalResult(
        problem="计算 ∫₀¹ x² dx 的精确值",
        answer="1/3",
        answer_latex=r"\frac{1}{3}",
        precision=PrecisionType.EXACT,
        confidence=0.95,
        steps=[
            StepResult(
                step_id=1,
                tool_used="sympy_integrate",
                input_expr="Integral(x**2, (x, 0, 1))",
                output_raw="1/3",
                output_latex=r"\frac{1}{3}",
                precision=PrecisionType.EXACT,
                verification=[
                    VerificationRecord(
                        method=VerificationMethod.NUMERICAL_CROSS,
                        passed=True,
                        detail="数值交叉验证通过: |1/3 - 0.3333| < 1e-10",
                    )
                ],
            ),
        ],
        verification_summary=[
            VerificationRecord(
                method=VerificationMethod.SUBSTITUTION,
                passed=True,
                detail="代入校验通过",
            ),
            VerificationRecord(
                method=VerificationMethod.SYMBOLIC_EQUIVALENCE,
                passed=True,
                detail="符号等价验证通过",
            ),
        ],
        explanation="利用幂函数积分公式 ∫ xⁿ dx = xⁿ⁺¹/(n+1)，代入 n=2 得 1/3。",
        retries_used=0,
    )


@pytest.fixture
def minimal_result() -> FinalResult:
    """Result with no steps, no verification, no explanation."""
    return FinalResult(
        problem="1 + 1 = ?",
        answer="2",
        precision=PrecisionType.EXACT,
        confidence=0.5,
    )


@pytest.fixture
def failed_step_result() -> FinalResult:
    """Result with a failed step."""
    return FinalResult(
        problem="求解 x/0 = 1",
        answer="无解",
        precision=PrecisionType.EXACT,
        confidence=0.1,
        steps=[
            StepResult(
                step_id=1,
                tool_used="sympy_solve",
                input_expr="x/0 = 1",
                error="ZeroDivisionError",
                precision=PrecisionType.EXACT,
            ),
        ],
        verification_summary=[
            VerificationRecord(
                method=VerificationMethod.NONE,
                passed=False,
                detail="验证失败: 无法求解",
            ),
        ],
    )


# ── HTML Exporter Tests ───────────────────────────────────

class TestHTMLHelpers:
    """Test HTML helper functions."""

    def test_escape_basic(self):
        assert _escape("<script>") == "&lt;script&gt;"
        assert _escape('a & "b"') == 'a &amp; &quot;b&quot;'

    def test_escape_safe(self):
        assert _escape("hello world") == "hello world"

    def test_math_display_latex_preferred(self):
        result = _math_display("x**2", r"\frac{x^2}{1}")
        assert r"\frac{x^2}{1}" in result
        assert "$$" in result

    def test_math_display_fallback_code(self):
        result = _math_display("x**2", "")
        assert "<code>" in result
        assert "x**2" in result

    def test_math_display_empty(self):
        assert _math_display("", "") == ""


class TestRenderSteps:
    """Test step rendering."""

    def test_no_steps(self):
        html = _render_steps([])
        assert "无步骤" in html

    def test_success_step(self, sample_result):
        html = _render_steps(sample_result.steps)
        assert "步骤 1" in html
        assert "sympy_integrate" in html
        assert "成功" in html
        assert "精确" in html

    def test_failed_step(self, failed_step_result):
        html = _render_steps(failed_step_result.steps)
        assert "失败" in html
        assert "ZeroDivisionError" in html

    def test_step_verification(self, sample_result):
        html = _render_steps(sample_result.steps)
        assert "数值交叉验证" in html


class TestRenderVerification:
    """Test verification report rendering."""

    def test_no_records(self):
        html = _render_verification([], 0.0)
        assert "未执行" in html

    def test_passed_records(self, sample_result):
        html = _render_verification(
            sample_result.verification_summary, sample_result.confidence,
        )
        assert "通过" in html
        assert "substitution" in html
        assert "95%" in html

    def test_failed_record(self, failed_step_result):
        html = _render_verification(
            failed_step_result.verification_summary, 0.1,
        )
        assert "失败" in html
        assert "10%" in html


class TestRenderHTML:
    """Test full HTML rendering."""

    def test_full_result(self, sample_result):
        doc = render_html(sample_result)
        assert "<!DOCTYPE html>" in doc
        assert "MathJax" in doc
        assert r"\frac{1}{3}" in doc
        assert "计算" in doc
        assert "解答说明" in doc
        assert "精确" in doc
        assert "95%" in doc
        assert "Jiangsheng Yu" in doc

    def test_minimal_result(self, minimal_result):
        doc = render_html(minimal_result)
        assert "<!DOCTYPE html>" in doc
        assert "1 + 1" in doc
        assert "解答说明" not in doc  # no explanation
        assert "未执行" in doc  # no verification

    def test_approximate_result(self):
        r = FinalResult(
            problem="π ≈ ?",
            answer="3.14159",
            precision=PrecisionType.APPROXIMATE,
            confidence=0.7,
        )
        doc = render_html(r)
        assert "近似" in doc
        assert "badge-yellow" in doc


class TestExportHTML:
    """Test file export."""

    def test_export_creates_file(self, tmp_path, sample_result):
        out = export_html(sample_result, tmp_path / "report.html")
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content
        assert len(content) > 100

    def test_export_creates_dirs(self, tmp_path, sample_result):
        deep = tmp_path / "a" / "b" / "report.html"
        out = export_html(sample_result, deep)
        assert out.exists()

    def test_export_utf8(self, tmp_path, sample_result):
        out = export_html(sample_result, tmp_path / "r.html")
        content = out.read_bytes()
        assert "utf-8" in content.decode("utf-8").lower()


# ── LaTeX Exporter Tests ──────────────────────────────────

class TestTexEscape:
    """Test LaTeX special char escaping."""

    def test_backslash(self):
        result = _tex_escape("\\")
        assert "textbackslash" in result

    def test_all_specials(self):
        result = _tex_escape("& % $ # _ { } ~ ^")
        for c in ("\\&", "\\%", "\\$", "\\#", "\\_", "\\{", "\\}"):
            assert c in result
        assert "\\textasciitilde{}" in result
        assert "\\textasciicircum{}" in result

    def test_plain_text(self):
        assert _tex_escape("hello world") == "hello world"

    def test_combined(self):
        assert _tex_escape("100%") == "100\\%"


class TestMathTex:
    """Test LaTeX math rendering helpers."""

    def test_prefer_latex(self):
        result = _math_tex("x**2", r"x^{2}")
        assert r"x^{2}" in result

    def test_fallback_verb(self):
        result = _math_tex("x**2", "")
        assert "verb" in result.lower() or "texttt" in result.lower() or "x**2" in result

    def test_display_math(self):
        result = _math_display_tex("x", r"x^2")
        assert r"x^2" in result


class TestRenderStepsTex:
    """Test LaTeX step rendering."""

    def test_empty(self):
        tex = _render_steps_tex([])
        assert "无步骤" in tex or "没有" in tex or tex.strip() != ""

    def test_with_steps(self, sample_result):
        tex = _render_steps_tex(sample_result.steps)
        assert "sympy" in tex.lower() or "integrate" in tex.lower()


class TestRenderVerificationTex:
    """Test LaTeX verification rendering."""

    def test_empty(self):
        tex = _render_verification_tex([], 0.0)
        assert tex  # non-empty

    def test_with_records(self, sample_result):
        tex = _render_verification_tex(
            sample_result.verification_summary, 0.95,
        )
        assert "substitution" in tex


class TestRenderLatex:
    """Test full LaTeX rendering."""

    def test_full_result(self, sample_result):
        doc = render_latex(sample_result)
        assert r"\documentclass" in doc
        assert r"\begin{document}" in doc
        assert r"\end{document}" in doc
        assert r"\frac{1}{3}" in doc
        assert "Jiangsheng Yu" in doc

    def test_minimal_result(self, minimal_result):
        doc = render_latex(minimal_result)
        assert r"\documentclass" in doc
        assert "1 + 1" in doc or "1 \\+" in doc


class TestExportLatex:
    """Test LaTeX file export."""

    def test_export_creates_file(self, tmp_path, sample_result):
        out = export_latex(sample_result, tmp_path / "report.tex")
        assert out.exists()
        assert out.suffix == ".tex"
        content = out.read_text(encoding="utf-8")
        assert r"\documentclass" in content

    def test_export_creates_dirs(self, tmp_path, sample_result):
        deep = tmp_path / "x" / "y" / "report.tex"
        out = export_latex(sample_result, deep)
        assert out.exists()


class TestFindCompiler:
    """Test LaTeX compiler detection."""

    def test_returns_string_or_none(self):
        result = _find_latex_compiler()
        assert result is None or isinstance(result, str)

    @patch("shutil.which", side_effect=lambda cmd: "/usr/bin/xelatex" if cmd == "xelatex" else None)
    def test_prefers_xelatex(self, mock_which):
        assert _find_latex_compiler() == "xelatex"

    @patch("os.access", return_value=False)
    @patch("os.path.isfile", return_value=False)
    @patch("shutil.which", return_value=None)
    def test_none_if_missing(self, mock_which, mock_isfile, mock_access):
        assert _find_latex_compiler() is None


class TestCompilePdf:
    """Test PDF compilation (mocked)."""

    @patch("os.access", return_value=False)
    @patch("os.path.isfile", return_value=False)
    @patch("shutil.which", return_value=None)
    def test_no_compiler(self, mock_which, mock_isfile, mock_access, tmp_path, sample_result):
        tex_file = tmp_path / "test.tex"
        tex_file.write_text(render_latex(sample_result), encoding="utf-8")
        result = compile_pdf(tex_file)
        assert result is None

    @patch("shutil.which", return_value="/usr/bin/xelatex")
    @patch("subprocess.run")
    def test_success(self, mock_run, mock_which, tmp_path, sample_result):
        tex_file = tmp_path / "test.tex"
        tex_file.write_text(render_latex(sample_result), encoding="utf-8")

        # Simulate that xelatex creates a PDF
        pdf_file = tmp_path / "test.pdf"
        mock_run.return_value = MagicMock(returncode=0)

        def side_effect(*args, **kwargs):
            pdf_file.write_text("fake pdf", encoding="utf-8")
            return MagicMock(returncode=0)

        mock_run.side_effect = side_effect

        result = compile_pdf(tex_file, output_dir=tmp_path)
        assert result is not None
        assert result.suffix == ".pdf"


class TestExportPdf:
    """Test export_pdf function (mocked)."""

    @patch("os.access", return_value=False)
    @patch("os.path.isfile", return_value=False)
    @patch("shutil.which", return_value=None)
    def test_fallback_no_compiler(self, mock_which, mock_isfile, mock_access, tmp_path, sample_result):
        out = export_pdf(sample_result, tmp_path / "out.pdf")
        assert out is None  # no compiler → None

    def test_keep_tex(self, tmp_path, sample_result):
        # Even if PDF compilation fails, keep_tex should save .tex
        with patch("shutil.which", return_value=None), \
             patch("os.path.isfile", return_value=False), \
             patch("os.access", return_value=False):
            export_pdf(sample_result, tmp_path / "out.pdf", keep_tex=True)
            tex_file = tmp_path / "out.tex"
            assert tex_file.exists()


# ── CLI Integration Smoke Tests ───────────────────────────

class TestCLIExport:
    """Test do_export and auto filename."""

    def test_auto_filename_html(self):
        from math_agent.main import _auto_export_filename
        name = _auto_export_filename("计算积分", "html")
        assert name.endswith(".html")
        assert "计算积分" in name

    def test_auto_filename_pdf(self):
        from math_agent.main import _auto_export_filename
        name = _auto_export_filename("x^2 + 1 = 0", "pdf")
        assert name.endswith(".pdf")

    def test_do_export_html(self, tmp_path, sample_result):
        from math_agent.main import do_export
        path = str(tmp_path / "test_export.html")
        do_export(sample_result, "html", path)
        assert Path(path).exists()

    def test_do_export_latex(self, tmp_path, sample_result):
        from math_agent.main import do_export
        path = str(tmp_path / "test_export.tex")
        do_export(sample_result, "latex", path)
        assert Path(path).exists()
