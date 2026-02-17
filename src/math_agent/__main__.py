"""
允许通过 ``python -m math_agent`` 方式运行本包。

用法示例::

    # 单次查询
    python -m math_agent "求解方程 x^2 - 4 = 0"

    # 交互模式
    python -m math_agent --interactive

    # 纯 CAS 模式（无需 LLM）
    python -m math_agent --no-llm -i

    # 导出为 PDF
    python -m math_agent "求极限" --export-pdf output/result.pdf
"""
from math_agent.main import main

main()
