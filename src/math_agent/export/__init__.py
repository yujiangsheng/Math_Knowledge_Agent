"""
导出层 — 将推理结果导出为 HTML / LaTeX / PDF

本包支持将完整的推理过程（含步骤、验证、解释）导出为多种格式：

- **HTML**: MathJax 数学公式渲染，自适应浅色/深色主题，支持打印
- **LaTeX**: ctex 中文支持，amsmath/amssymb 专业排版，tcolorbox 信息框
- **PDF**: 自动检测 XeLaTeX/pdfLaTeX，编译后清理中间文件

使用示例::

    from math_agent.export import export_html, export_latex, export_pdf

    # 假设 result 是 FinalResult 对象
    export_html(result, "output/result.html")
    export_latex(result, "output/result.tex")
    export_pdf(result, "output/result.pdf")
"""

from math_agent.export.html_exporter import export_html  # noqa: F401
from math_agent.export.latex_exporter import export_latex, export_pdf  # noqa: F401
