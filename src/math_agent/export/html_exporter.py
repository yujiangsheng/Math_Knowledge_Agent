"""
HTML Exporter — 将 FinalResult 导出为独立 HTML 文件

特性:
  - 自包含 HTML（内嵌 CSS，引用外部 MathJax CDN）
  - MathJax 3.x 渲染 LaTeX/AsciiMath 数学公式
  - 响应式布局 + 暗色模式 + 打印友好
  - 包含完整求解过程、验证报告、置信度色条

导出结构:
  ┌───────────────────────────┐
  │  标题 (问题描述)           │
  │  元信息 (题型/置信度/时间) │
  ├───────────────────────────┤
  │  求解步骤 (逐步展示)       │
  │  ├ 步骤 1: 工具 / 表达式   │
  │  ├ 步骤 2: ...             │
  │  └ 最终答案                │
  ├───────────────────────────┤
  │  验证报告 (逐条策略结果)   │
  │  置信度进度条              │
  └───────────────────────────┘

用法:
  >>> from math_agent.export.html_exporter import export_html
  >>> path = export_html(result, "output.html")
"""

from __future__ import annotations

import html
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from math_agent.models.result import FinalResult, StepResult, VerificationRecord

logger = logging.getLogger(__name__)

# ── HTML 模板 ──────────────────────────────────────────────

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Math Knowledge Agent — {title_escaped}</title>
  <script>
    window.MathJax = {{
      tex: {{
        inlineMath: [['$', '$'], ['\\(', '\\)']],
        displayMath: [['$$', '$$'], ['\\[', '\\]']]
      }},
      svg: {{ fontCache: 'global' }}
    }};
  </script>
  <script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>
  <style>
    :root {{
      --bg: #ffffff;
      --fg: #1a1a2e;
      --accent: #0f3460;
      --green: #16a34a;
      --red: #dc2626;
      --yellow: #ca8a04;
      --blue: #2563eb;
      --gray: #6b7280;
      --border: #e5e7eb;
      --code-bg: #f3f4f6;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #1a1a2e;
        --fg: #e2e8f0;
        --accent: #60a5fa;
        --border: #374151;
        --code-bg: #1e293b;
      }}
    }}
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
      font-family: "Noto Sans SC", "Helvetica Neue", Arial, sans-serif;
      line-height: 1.7;
      color: var(--fg);
      background: var(--bg);
      max-width: 860px;
      margin: 0 auto;
      padding: 2rem 1.5rem;
    }}
    h1 {{ font-size: 1.6rem; margin-bottom: 0.5rem; color: var(--accent); }}
    h2 {{ font-size: 1.25rem; margin-top: 2rem; margin-bottom: 0.75rem; border-bottom: 2px solid var(--border); padding-bottom: 0.3rem; }}
    h3 {{ font-size: 1.05rem; margin-top: 1.2rem; margin-bottom: 0.5rem; }}
    .meta {{ color: var(--gray); font-size: 0.85rem; margin-bottom: 1.5rem; }}
    .answer-box {{
      background: linear-gradient(135deg, #ecfdf5, #f0fdf4);
      border: 2px solid var(--green);
      border-radius: 12px;
      padding: 1.2rem 1.5rem;
      margin: 1.5rem 0;
      text-align: center;
    }}
    .answer-box .label {{ font-size: 0.85rem; color: var(--gray); margin-bottom: 0.3rem; }}
    .answer-box .value {{ font-size: 1.4rem; font-weight: 700; color: var(--green); }}
    .answer-box .info {{ font-size: 0.8rem; color: var(--gray); margin-top: 0.5rem; }}
    .badge {{
      display: inline-block;
      padding: 0.15rem 0.6rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
    }}
    .badge-green {{ background: #dcfce7; color: #166534; }}
    .badge-red {{ background: #fee2e2; color: #991b1b; }}
    .badge-yellow {{ background: #fef9c3; color: #854d0e; }}
    .badge-blue {{ background: #dbeafe; color: #1e40af; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 0.75rem 0;
      font-size: 0.9rem;
    }}
    th, td {{
      padding: 0.5rem 0.75rem;
      border: 1px solid var(--border);
      text-align: left;
    }}
    th {{ background: var(--code-bg); font-weight: 600; }}
    .step-card {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1rem;
      margin: 0.75rem 0;
    }}
    .step-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 0.5rem;
    }}
    .step-header .step-num {{ font-weight: 700; color: var(--accent); }}
    code {{
      background: var(--code-bg);
      padding: 0.15rem 0.4rem;
      border-radius: 4px;
      font-size: 0.88rem;
      font-family: "Fira Code", "Menlo", monospace;
    }}
    pre {{
      background: var(--code-bg);
      padding: 1rem;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 0.85rem;
      margin: 0.5rem 0;
    }}
    .explanation {{ margin: 1rem 0; white-space: pre-wrap; }}
    .footer {{
      margin-top: 3rem;
      padding-top: 1rem;
      border-top: 1px solid var(--border);
      font-size: 0.8rem;
      color: var(--gray);
      text-align: center;
    }}
    @media print {{
      body {{ max-width: 100%; padding: 1cm; }}
      .answer-box {{ border-color: #000; }}
    }}
  </style>
</head>
<body>

<h1>📐 数学知识智能体 — 求解报告</h1>
<div class="meta">生成时间: {timestamp} &nbsp;|&nbsp; Math Knowledge Agent v0.1.0</div>

<h2>题目</h2>
<p>{problem_html}</p>

<div class="answer-box">
  <div class="label">最终答案</div>
  <div class="value">{answer_display}</div>
  <div class="info">
    精度: <span class="badge {precision_badge_class}">{precision_label}</span>
    &nbsp; 置信度: <span class="badge {confidence_badge_class}">{confidence_pct}</span>
    &nbsp; 重试: {retries} 次
  </div>
</div>

{explanation_section}

<h2>求解步骤</h2>
{steps_html}

<h2>验证报告</h2>
{verification_html}

<div class="footer">
  由 <strong>Math Knowledge Agent</strong> 自动生成 &nbsp;|&nbsp; © Jiangsheng Yu &nbsp;|&nbsp; MIT License
</div>

</body>
</html>
"""


def _escape(text: str) -> str:
    """HTML 转义"""
    return html.escape(text)


def _math_display(expr: str, latex: str = "") -> str:
    """渲染数学表达式（优先 LaTeX）"""
    if latex:
        return f"$${latex}$$"
    if expr:
        return f"<code>{_escape(expr)}</code>"
    return ""


def _render_steps(steps: list[StepResult]) -> str:
    """渲染步骤卡片"""
    if not steps:
        return "<p>（无步骤记录）</p>"

    parts = []
    for sr in steps:
        status_badge = (
            '<span class="badge badge-green">✓ 成功</span>'
            if sr.success
            else f'<span class="badge badge-red">✗ 失败: {_escape(sr.error or "")}</span>'
        )
        precision_badge = (
            '<span class="badge badge-blue">精确</span>'
            if sr.precision.value == "exact"
            else '<span class="badge badge-yellow">近似</span>'
        )

        output_display = _math_display(sr.output_raw, sr.output_latex)

        # Verification for this step
        v_lines = ""
        if sr.verification:
            v_items = []
            for v in sr.verification:
                v_icon = "✅" if v.passed else "❌"
                v_items.append(
                    f"<li>{v_icon} <strong>{_escape(v.method.value)}</strong>: "
                    f"{_escape(v.detail[:120])}</li>"
                )
            v_lines = f'<ul style="font-size:0.85rem; margin-top:0.3rem;">{"".join(v_items)}</ul>'

        parts.append(f"""
<div class="step-card">
  <div class="step-header">
    <span class="step-num">步骤 {sr.step_id}</span>
    <span>{status_badge} {precision_badge}</span>
  </div>
  <table>
    <tr><th style="width:80px;">工具</th><td><code>{_escape(sr.tool_used)}</code></td></tr>
    <tr><th>输入</th><td>{_math_display(sr.input_expr)}</td></tr>
    <tr><th>输出</th><td>{output_display}</td></tr>
  </table>
  {v_lines}
</div>""")

    return "\n".join(parts)


def _render_verification(records: list[VerificationRecord], confidence: float) -> str:
    """渲染验证报告表格"""
    if not records:
        return '<p>⚠️ 未执行任何验证</p>'

    rows = []
    for v in records:
        icon = "✅" if v.passed else "❌"
        status_class = "badge-green" if v.passed else "badge-red"
        rows.append(
            f'<tr>'
            f'<td><span class="badge {status_class}">{icon} {"通过" if v.passed else "失败"}</span></td>'
            f'<td><code>{_escape(v.method.value)}</code></td>'
            f'<td>{_escape(v.detail[:200])}</td>'
            f'</tr>'
        )

    table = (
        '<table>'
        '<thead><tr><th style="width:80px;">状态</th><th style="width:160px;">验证方法</th><th>详情</th></tr></thead>'
        '<tbody>' + "\n".join(rows) + '</tbody>'
        '</table>'
    )

    conf_class = "badge-green" if confidence >= 0.8 else ("badge-yellow" if confidence >= 0.5 else "badge-red")
    table += f'<p style="margin-top:0.75rem;">综合置信度: <span class="badge {conf_class}">{confidence:.0%}</span></p>'
    return table


def render_html(result: FinalResult) -> str:
    """
    将 FinalResult 渲染为完整 HTML 字符串

    Args:
        result: 求解结果

    Returns:
        完整 HTML 文档字符串
    """
    precision_label = "精确" if result.precision.value == "exact" else "近似"
    precision_badge = "badge-blue" if result.precision.value == "exact" else "badge-yellow"
    confidence_pct = f"{result.confidence:.0%}"
    conf_badge = "badge-green" if result.confidence >= 0.8 else ("badge-yellow" if result.confidence >= 0.5 else "badge-red")

    # Answer display — prefer LaTeX
    if result.answer_latex:
        answer_display = f"$${result.answer_latex}$$"
    else:
        answer_display = f"<code>{_escape(result.answer)}</code>"

    # Explanation section
    explanation_section = ""
    if result.explanation:
        explanation_section = (
            f'<h2>解答说明</h2>\n'
            f'<div class="explanation">{_escape(result.explanation)}</div>'
        )

    return _HTML_TEMPLATE.format(
        title_escaped=_escape(result.problem[:80]),
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        problem_html=_escape(result.problem),
        answer_display=answer_display,
        precision_label=precision_label,
        precision_badge_class=precision_badge,
        confidence_pct=confidence_pct,
        confidence_badge_class=conf_badge,
        retries=result.retries_used,
        explanation_section=explanation_section,
        steps_html=_render_steps(result.steps),
        verification_html=_render_verification(result.verification_summary, result.confidence),
    )


def export_html(result: FinalResult, output_path: str | Path) -> Path:
    """
    将 FinalResult 导出为 HTML 文件

    Args:
        result: 求解结果
        output_path: 输出文件路径

    Returns:
        写入的文件路径
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    content = render_html(result)
    path.write_text(content, encoding="utf-8")

    logger.info("HTML exported to %s (%d bytes)", path, len(content))
    return path
