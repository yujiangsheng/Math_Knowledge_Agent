r"""
LaTeX / PDF Exporter — 将 FinalResult 导出为 LaTeX 源文件并编译 PDF

特性:
  - 生成完整 LaTeX 文档（ctex 宏包支持中文）
  - amsmath / amssymb 数学排版
  - 自动调用 xelatex 或 pdflatex 编译为 PDF
  - 包含求解步骤表格、验证报告、置信度
  - 无外部 Python 依赖（仅需系统安装 TeX 发行版）

编译需求:
  macOS:  brew install --cask mactex  (或 basictex + 按需 tlmgr install)
  Linux:  sudo apt install texlive-full  (或 texlive-xetex + texlive-lang-chinese)
  Windows: 安装 MiKTeX 或 TeX Live
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from math_agent.models.result import FinalResult, StepResult, VerificationRecord

logger = logging.getLogger(__name__)


# ── LaTeX 工具函数 ──────────────────────────────────────

def _tex_escape(text: str) -> str:
    """转义 LaTeX 特殊字符"""
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def _markdown_to_latex(text: str) -> str:
    """将含 LaTeX 数学公式的 Markdown 转换为纯 LaTeX

    保留 $$...$$, $...$, \\[...\\], \\(...\\) 数学块，
    将 Markdown 结构（标题、列表、粗体）转换为 LaTeX 命令。
    """
    import re

    # ── 1. 提取并保护所有数学块 ──
    # 使用纯字母数字占位符，避免 _tex_escape 破坏
    math_blocks: list[str] = []

    def _save_math(m: re.Match) -> str:
        idx = len(math_blocks)
        math_blocks.append(m.group(0))
        return f"MPLH{idx}EBLK"

    # Display math (longest delimiters first)
    protected = re.sub(r'\$\$[\s\S]*?\$\$', _save_math, text)
    protected = re.sub(r'\\\[[\s\S]*?\\\]', _save_math, protected)
    # Inline math
    protected = re.sub(r'\$([^$\n]+?)\$', _save_math, protected)
    protected = re.sub(r'\\\(.*?\\\)', _save_math, protected)

    # ── 2. 逐行 Markdown → LaTeX ──
    lines = protected.split('\n')
    out: list[str] = []
    list_env: str | None = None  # 'itemize' | 'enumerate' | None

    def close_list() -> None:
        nonlocal list_env
        if list_env:
            out.append(f'\\end{{{list_env}}}')
            list_env = None

    for raw_line in lines:
        s = raw_line.strip()

        # ── Headings ──
        hm = re.match(r'^(#{1,4})\s+(.*)', s)
        if hm:
            close_list()
            depth = len(hm.group(1))
            cmd = ['section', 'subsection', 'subsubsection', 'paragraph'][depth - 1]
            out.append(f'\\{cmd}{{{_tex_escape(hm.group(2))}}}')
            out.append('')
            continue

        # ── Numbered list ──
        nm = re.match(r'^\s*\d+\.\s+(.*)', s)
        if nm:
            if list_env != 'enumerate':
                close_list()
                out.append(r'\begin{enumerate}')
                list_env = 'enumerate'
            out.append(f'  \\item {_tex_escape(nm.group(1))}')
            continue

        # ── Bullet list ──
        bm = re.match(r'^\s*[-*]\s+(.*)', s)
        if bm:
            if list_env != 'itemize':
                close_list()
                out.append(r'\begin{itemize}')
                list_env = 'itemize'
            out.append(f'  \\item {_tex_escape(bm.group(1))}')
            continue

        # ── Blank line → close list ──
        if not s:
            close_list()
            out.append('')
            continue

        # ── Regular text / math placeholder line ──
        out.append(_tex_escape(s))

    close_list()

    # ── 3. 合并并还原数学块 ──
    output = '\n'.join(out)
    for i, block in enumerate(math_blocks):
        output = output.replace(f'MPLH{i}EBLK', block)

    # ── 4. Markdown 粗体 **text** → \textbf{text} ──
    output = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', output)

    return output


def _math_tex(expr: str, latex: str = "") -> str:
    """渲染数学表达式"""
    if latex:
        return f"${latex}$"
    if expr:
        # 截取前 60 个字符，替换换行为空格，用 verb（短）或 texttt（长）
        clean = expr.replace('\n', ' ').replace('\r', '')[:60]
        if len(clean) < 60 and '|' not in clean:
            return f"\\verb|{clean}|"
        else:
            return f"\\texttt{{{_tex_escape(clean)}...}}"
    return "—"


def _math_display_tex(expr: str, latex: str = "") -> str:
    """块级数学显示"""
    if latex:
        return f"\\[\n{latex}\n\\]"
    if expr:
        return f"\\[\n\\texttt{{{_tex_escape(expr)}}}\n\\]"
    return ""


# ── LaTeX 模板 ──────────────────────────────────────────

_LATEX_TEMPLATE = r"""\documentclass[a4paper, 11pt]{{article}}

% ── 中文支持 ──
\usepackage[UTF8]{{ctex}}

% ── 数学 ──
\usepackage{{amsmath, amssymb, amsthm}}

% ── 表格 & 布局 ──
\usepackage{{booktabs, longtable, array, tabularx}}
\usepackage{{geometry}}
\geometry{{margin=2.5cm}}

% ── 颜色 & 链接 ──
\usepackage{{xcolor, hyperref}}
\definecolor{{green}}{{HTML}}{{16a34a}}
\definecolor{{red}}{{HTML}}{{dc2626}}
\definecolor{{blue}}{{HTML}}{{2563eb}}
\definecolor{{gray}}{{HTML}}{{6b7280}}
\definecolor{{boxbg}}{{HTML}}{{f0fdf4}}

% ── 代码 ──
\usepackage{{fancyvrb}}

% ── 箱体 ──
\usepackage{{tcolorbox}}
\tcbuselibrary{{skins, breakable}}

% ── 页眉页脚 ──
\usepackage{{fancyhdr}}
\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[L]{{\small Math Knowledge Agent}}
\fancyhead[R]{{\small {date}}}
\fancyfoot[C]{{\thepage}}

% ── 标题 ──
\title{{\textbf{{数学知识智能体 --- 求解报告}}}}
\author{{Math Knowledge Agent}}
\date{{{date}}}

\begin{{document}}
\maketitle

% ═══════════════════════════════════════
\section{{题目}}
{problem_tex}

% ═══════════════════════════════════════
\section{{最终答案}}

\begin{{tcolorbox}}[
  colback=boxbg, colframe=green, 
  title=\textbf{{答案}}, fonttitle=\large,
  boxrule=1pt, arc=4pt
]
{answer_display_tex}

\medskip
\small
\textbf{{精度:}} {precision_label} \quad
\textbf{{置信度:}} {confidence_pct} \quad
\textbf{{重试:}} {retries} 次
\end{{tcolorbox}}

{explanation_section_tex}

% ═══════════════════════════════════════
\section{{求解步骤}}
{steps_tex}

% ═══════════════════════════════════════
\section{{验证报告}}
{verification_tex}

\vfill
\begin{{center}}
\small\color{{gray}}
由 \textbf{{Math Knowledge Agent}} 自动生成 \quad|\quad \copyright\ Jiangsheng Yu \quad|\quad MIT License
\end{{center}}

\end{{document}}
"""


def _render_steps_tex(steps: list[StepResult]) -> str:
    """渲染步骤为 LaTeX"""
    if not steps:
        return "（无步骤记录）"

    parts = []
    for sr in steps:
        status = r"\textcolor{green}{\checkmark\ 成功}" if sr.success else r"\textcolor{red}{\texttimes\ 失败}"
        precision = "精确" if sr.precision.value == "exact" else "近似"

        output = _math_tex(sr.output_raw, sr.output_latex)

        # Use description list instead of tabularx (avoids \verb fragility)
        input_display = _tex_escape(sr.input_expr[:80]) if sr.input_expr else "—"
        output_display = _tex_escape(sr.output_raw[:80]) if sr.output_raw else "—"
        if sr.output_latex:
            output_display = f"${sr.output_latex}$"

        parts.append(rf"""
\subsection*{{步骤 {sr.step_id}: \texttt{{{_tex_escape(sr.tool_used)}}} \hfill {status}}}

\begin{{description}}
  \item[\textnormal{{\textbf{{工具}}}}] \texttt{{{_tex_escape(sr.tool_used)}}}
  \item[\textnormal{{\textbf{{输入}}}}] {input_display}
  \item[\textnormal{{\textbf{{输出}}}}] {output_display}
  \item[\textnormal{{\textbf{{精度}}}}] {precision}
\end{{description}}
""")

        # Verification for this step
        if sr.verification:
            v_items = []
            for v in sr.verification:
                icon = r"\textcolor{green}{\checkmark}" if v.passed else r"\textcolor{red}{\texttimes}"
                detail_escaped = _tex_escape(v.detail[:100])
                v_items.append(
                    rf"  \item {icon}\ \textbf{{{_tex_escape(v.method.value)}}}: {detail_escaped}"
                )
            parts.append("\\begin{itemize}\n" + "\n".join(v_items) + "\n\\end{itemize}")

    return "\n".join(parts)


def _render_verification_tex(records: list[VerificationRecord], confidence: float) -> str:
    """渲染验证报告为 LaTeX"""
    if not records:
        return r"\textit{⚠ 未执行任何验证}"

    rows = []
    for v in records:
        icon = r"\textcolor{green}{\checkmark\ 通过}" if v.passed else r"\textcolor{red}{\texttimes\ 失败}"
        detail = _tex_escape(v.detail[:120])
        method = _tex_escape(v.method.value)
        rows.append(f"  {icon} & \\texttt{{{method}}} & {detail} \\\\")

    table = (
        r"\begin{longtable}{l l p{8cm}}" + "\n"
        r"\toprule" + "\n"
        r"\textbf{状态} & \textbf{验证方法} & \textbf{详情} \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" + "\n"
        r"\end{longtable}" + "\n"
    )

    conf_color = "green" if confidence >= 0.8 else ("orange" if confidence >= 0.5 else "red")
    table += rf"\textbf{{综合置信度:}} \textcolor{{{conf_color}}}{{{confidence:.0%}}}"
    return table


def render_latex(result: FinalResult) -> str:
    """
    将 FinalResult 渲染为 LaTeX 文档字符串

    Args:
        result: 求解结果

    Returns:
        完整 LaTeX 文档字符串
    """
    precision_label = "精确" if result.precision.value == "exact" else "近似"
    confidence_pct = f"{result.confidence:.0%}"

    # Answer display
    if result.answer_latex:
        answer_display = f"\\[\n{result.answer_latex}\n\\]"
    else:
        answer_display = f"\\verb|{result.answer}|" if len(result.answer) < 80 else _tex_escape(result.answer)

    # Explanation
    explanation_section = ""
    if result.explanation:
        explanation_section = (
            "\\section{解答说明}\n\n"
            + _markdown_to_latex(result.explanation)
        )

    return _LATEX_TEMPLATE.format(
        date=datetime.now().strftime("%Y-%m-%d"),
        problem_tex=_tex_escape(result.problem),
        answer_display_tex=answer_display,
        precision_label=precision_label,
        confidence_pct=confidence_pct,
        retries=result.retries_used,
        explanation_section_tex=explanation_section,
        steps_tex=_render_steps_tex(result.steps),
        verification_tex=_render_verification_tex(result.verification_summary, result.confidence),
    )


def export_latex(result: FinalResult, output_path: str | Path) -> Path:
    """
    将 FinalResult 导出为 LaTeX (.tex) 文件

    Args:
        result: 求解结果
        output_path: 输出文件路径 (.tex)

    Returns:
        写入的文件路径
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    content = render_latex(result)
    path.write_text(content, encoding="utf-8")

    logger.info("LaTeX exported to %s (%d bytes)", path, len(content))
    return path


def _find_latex_compiler() -> str | None:
    """查找可用的 LaTeX 编译器（优先 xelatex）"""
    for cmd in ("xelatex", "pdflatex", "lualatex"):
        if shutil.which(cmd):
            return cmd
    # macOS MacTeX: binaries often at /Library/TeX/texbin but not in PATH
    for cmd in ("xelatex", "pdflatex", "lualatex"):
        mac_path = f"/Library/TeX/texbin/{cmd}"
        if os.path.isfile(mac_path) and os.access(mac_path, os.X_OK):
            return mac_path
    return None


def compile_pdf(tex_path: str | Path, output_dir: str | Path | None = None, clean: bool = True) -> Path | None:
    """
    编译 .tex 文件为 PDF

    Args:
        tex_path: .tex 文件路径
        output_dir: PDF 输出目录（默认与 .tex 同目录）
        clean: 是否清理辅助文件 (.aux, .log, .out, .toc)

    Returns:
        PDF 文件路径，编译失败返回 None
    """
    tex_path = Path(tex_path)
    if not tex_path.exists():
        logger.error("TeX file not found: %s", tex_path)
        return None

    compiler = _find_latex_compiler()
    if compiler is None:
        logger.error(
            "未找到 LaTeX 编译器。请安装 TeX 发行版:\n"
            "  macOS:  brew install --cask mactex\n"
            "  Linux:  sudo apt install texlive-xetex texlive-lang-chinese\n"
            "  Windows: 安装 MiKTeX 或 TeX Live"
        )
        return None

    out_dir = Path(output_dir) if output_dir else tex_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use absolute paths to avoid cwd confusion
    tex_abs = tex_path.resolve()
    out_abs = out_dir.resolve()

    # 编译两次以确保交叉引用正确
    cmd = [
        compiler,
        "-interaction=nonstopmode",
        f"-output-directory={out_abs}",
        str(tex_abs),
    ]

    logger.info("Compiling PDF with %s ...", compiler)

    for run_num in (1, 2):
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
                cwd=str(tex_abs.parent),
            )
            if proc.returncode != 0:
                logger.error("LaTeX compilation failed (run %d):\n%s", run_num, proc.stdout[-2000:])
                # 仍尝试返回可能的 PDF
                break
        except subprocess.TimeoutExpired:
            logger.error("LaTeX compilation timed out")
            return None
        except FileNotFoundError:
            logger.error("Compiler '%s' not found", compiler)
            return None

    # 检查 PDF 是否生成
    pdf_name = tex_path.stem + ".pdf"
    pdf_path = out_abs / pdf_name
    if not pdf_path.exists():
        logger.error("PDF was not generated: %s", pdf_path)
        # 即使失败也清理辅助文件
        if clean:
            _clean_aux_files(out_abs, tex_path.stem)
        return None

    # 清理辅助文件
    if clean:
        _clean_aux_files(out_abs, tex_path.stem)

    logger.info("PDF generated: %s", pdf_path)
    return pdf_path


# xelatex / pdflatex 产生的所有中间文件扩展名
_AUX_EXTENSIONS = (
    ".aux", ".log", ".out", ".toc", ".lof", ".lot",
    ".fls", ".fdb_latexmk", ".synctex.gz", ".synctex(busy)",
    ".nav", ".snm", ".vrb", ".bbl", ".blg", ".idx", ".ind",
    ".ilg", ".bcf", ".run.xml",
)


def _clean_aux_files(directory: Path, stem: str) -> None:
    """删除 TeX 编译产生的所有辅助文件"""
    for ext in _AUX_EXTENSIONS:
        aux_file = directory / (stem + ext)
        if aux_file.exists():
            try:
                aux_file.unlink()
            except OSError:
                pass


def export_pdf(
    result: FinalResult,
    output_path: str | Path,
    keep_tex: bool = False,
) -> Path | None:
    """
    将 FinalResult 导出为 PDF

    工作流: FinalResult → .tex → xelatex → .pdf

    Args:
        result: 求解结果
        output_path: 输出 PDF 文件路径
        keep_tex: 是否保留中间 .tex 文件

    Returns:
        PDF 文件路径，失败返回 None
    """
    pdf_path = Path(output_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # 写入 .tex
    tex_path = pdf_path.with_suffix(".tex")
    export_latex(result, tex_path)

    # 编译
    compiled = compile_pdf(tex_path, output_dir=pdf_path.parent)

    # 清理 .tex（如果不保留）
    if not keep_tex and tex_path.exists():
        tex_path.unlink()

    return compiled
