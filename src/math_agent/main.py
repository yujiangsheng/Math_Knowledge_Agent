"""
CLI 入口 — 命令行交互界面

本模块提供 Math Knowledge Agent 的命令行接口，支持三种使用模式：

用法::

    # 单次查询
    python -m math_agent "求解方程 x^2 - 5x + 6 = 0"

    # 交互模式（支持 :html / :pdf / :latex / :off / :quit 命令）
    python -m math_agent --interactive

    # 纯 CAS 模式（无需 LLM API）
    python -m math_agent --no-llm "计算 integrate(x**2, x)"

    # 导出为 PDF / HTML / LaTeX
    python -m math_agent "求极限" --export-pdf output/result.pdf
    python -m math_agent "求解方程" --export-html output/result.html

    # 显示详细日志
    python -m math_agent -v "求导 sin(x)"

    # 通过 pip install -e . 安装后可直接使用
    math-agent "计算 integrate(x**2, x)"

功能:
    - Rich 终端美化输出（Panel、Markdown、彩色状态）
    - 自动创建 Orchestrator 实例（配置文件 + 环境变量）
    - 交互模式中实时切换导出格式
    - 自动生成导出文件名（时间戳 + 问题摘要）
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from math_agent.config import (
    get_llm_kwargs,
    get_orchestrator_config,
    get_verifier_config,
    load_config,
)
from math_agent.export.html_exporter import export_html
from math_agent.export.latex_exporter import export_latex, export_pdf
from math_agent.llm.client import LLMClient
from math_agent.orchestrator import Orchestrator

console = Console()


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Suppress noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def create_orchestrator(config_path: str | None = None, no_llm: bool = False) -> Orchestrator:
    """创建 Orchestrator 实例"""
    raw_config = load_config(config_path)

    orch_config = get_orchestrator_config(raw_config)
    verifier_config = get_verifier_config(raw_config)

    llm_client = None
    if not no_llm:
        llm_kwargs = get_llm_kwargs(raw_config)
        api_key = llm_kwargs.get("api_key") or os.environ.get("OPENAI_API_KEY", "")
        base_url = llm_kwargs.get("base_url") or os.environ.get("OPENAI_BASE_URL", "")
        # 本地 LLM (Ollama 等) 不需要 API key
        if api_key or base_url:
            if not api_key:
                llm_kwargs["api_key"] = "ollama"  # Ollama 不验证 key
            llm_client = LLMClient(**llm_kwargs)
        else:
            console.print(
                "[yellow]⚠ 未设置 OPENAI_API_KEY 或 base_url，将使用纯规则模式（无 LLM 规划/解释）[/yellow]"
            )

    return Orchestrator(
        llm_client=llm_client,
        config=orch_config,
        verifier_config=verifier_config,
    )


def _auto_export_filename(question: str, ext: str) -> str:
    """根据问题生成安全文件名"""
    import re, time
    safe = re.sub(r'[^\w\u4e00-\u9fff]+', '_', question)[:40].strip('_')
    ts = time.strftime('%Y%m%d_%H%M%S')
    return f"math_result_{ts}_{safe}.{ext}"


def do_export(result, fmt: str, path: str | None = None) -> None:
    """执行导出"""
    if path is None:
        path = _auto_export_filename(result.problem, fmt)

    if fmt == "html":
        out = export_html(result, path)
        console.print(f"[green]✓ HTML 已导出: {out}[/green]")
    elif fmt == "latex" or fmt == "tex":
        out = export_latex(result, path if path.endswith('.tex') else path + '.tex')
        console.print(f"[green]✓ LaTeX 已导出: {out}[/green]")
    elif fmt == "pdf":
        pdf_path = path if path.endswith('.pdf') else path.rsplit('.', 1)[0] + '.pdf'
        out = export_pdf(result, pdf_path, keep_tex=True)
        if out:
            console.print(f"[green]✓ PDF 已导出: {out}[/green]")
        else:
            # PDF 编译失败，回退到 LaTeX
            tex_path = pdf_path.rsplit('.', 1)[0] + '.tex'
            export_latex(result, tex_path)
            console.print(f"[yellow]⚠ PDF 编译失败（需要安装 TeX 发行版），已保存 LaTeX 源文件: {tex_path}[/yellow]")


def display_result(result, export_fmt: str | None = None, export_path: str | None = None) -> None:
    """Rich 格式化显示结果"""
    # Header
    precision_label = "精确" if result.precision.value == "exact" else "近似"
    confidence_pct = f"{result.confidence:.0%}"

    console.print()
    console.print(Panel(
        f"[bold green]{result.answer}[/bold green]\n"
        f"[dim]精度: {precision_label} | 置信度: {confidence_pct} | 重试: {result.retries_used} 次[/dim]",
        title="[bold]最终答案[/bold]",
        border_style="green" if result.confidence >= 0.8 else "yellow",
    ))

    # Explanation
    if result.explanation:
        console.print()
        console.print(Markdown(result.explanation))

    # Verification report
    console.print()
    console.print(Panel(
        result.verification_report(),
        title="验证报告",
        border_style="blue",
    ))

    # Export
    if export_fmt:
        do_export(result, export_fmt, export_path)


def interactive_mode(orchestrator: Orchestrator, export_fmt: str | None = None) -> None:
    """交互式模式"""
    export_hint = ""
    if not export_fmt:
        export_hint = (
            "\n提示: 输入 [bold yellow]:html[/bold yellow] / "
            "[bold yellow]:latex[/bold yellow] / "
            "[bold yellow]:pdf[/bold yellow] 切换自动导出格式，"
            "输入 [bold yellow]:noexport[/bold yellow] 关闭导出"
        )
    console.print(Panel(
        "[bold]数学知识智能体 (Math Knowledge Agent)[/bold]\n"
        "可验证 · 可追溯 · 可控的数学推理工作流\n\n"
        "输入数学问题，或输入 [bold red]quit[/bold red] 退出"
        + export_hint,
        border_style="cyan",
    ))

    current_export_fmt = export_fmt

    while True:
        try:
            question = console.input("\n[bold cyan]📐 问题> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            console.print("[dim]再见！[/dim]")
            break

        # 导出格式切换命令
        if question.startswith(":"):
            cmd = question[1:].lower().strip()
            if cmd in ("html", "latex", "tex", "pdf"):
                current_export_fmt = cmd
                console.print(f"[cyan]✓ 自动导出格式已设为: {cmd}[/cyan]")
            elif cmd in ("noexport", "none", "off"):
                current_export_fmt = None
                console.print("[cyan]✓ 已关闭自动导出[/cyan]")
            else:
                console.print(f"[yellow]未知命令: {question}[/yellow]")
            continue

        try:
            with console.status("[bold green]正在求解...[/bold green]"):
                result = orchestrator.solve(question)
            display_result(result, export_fmt=current_export_fmt)
        except Exception as exc:
            console.print(f"[red]错误: {exc}[/red]")
            logging.exception("Solve failed")


def single_query(
    orchestrator: Orchestrator,
    question: str,
    export_fmt: str | None = None,
    export_path: str | None = None,
) -> None:
    """单次查询模式"""
    try:
        with console.status("[bold green]正在求解...[/bold green]"):
            result = orchestrator.solve(question)
        display_result(result, export_fmt=export_fmt, export_path=export_path)
    except Exception as exc:
        console.print(f"[red]错误: {exc}[/red]")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Math Knowledge Agent — 可验证的数学推理工作流",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="数学问题（不指定则进入交互模式）",
    )
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="交互式模式",
    )
    parser.add_argument(
        "-c", "--config",
        default=None,
        help="配置文件路径 (默认: config/settings.yaml)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不使用 LLM（纯规则 + CAS 模式）",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="详细日志",
    )
    parser.add_argument(
        "--export-html",
        metavar="PATH",
        nargs="?",
        const="auto",
        default=None,
        help="导出结果为 HTML（可指定路径，不指定则自动命名）",
    )
    parser.add_argument(
        "--export-latex",
        metavar="PATH",
        nargs="?",
        const="auto",
        default=None,
        help="导出结果为 LaTeX .tex 文件",
    )
    parser.add_argument(
        "--export-pdf",
        metavar="PATH",
        nargs="?",
        const="auto",
        default=None,
        help="导出结果为 PDF（需要安装 TeX 发行版）",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    orchestrator = create_orchestrator(
        config_path=args.config,
        no_llm=args.no_llm,
    )

    # Determine export format
    export_fmt = None
    export_path = None
    if args.export_pdf is not None:
        export_fmt = "pdf"
        export_path = None if args.export_pdf == "auto" else args.export_pdf
    elif args.export_latex is not None:
        export_fmt = "latex"
        export_path = None if args.export_latex == "auto" else args.export_latex
    elif args.export_html is not None:
        export_fmt = "html"
        export_path = None if args.export_html == "auto" else args.export_html

    if args.question and not args.interactive:
        single_query(orchestrator, args.question, export_fmt=export_fmt, export_path=export_path)
    else:
        interactive_mode(orchestrator, export_fmt=export_fmt)


if __name__ == "__main__":
    main()
