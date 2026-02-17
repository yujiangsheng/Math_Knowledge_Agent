"""
LLM 集成层 — 大语言模型对接

本包提供与 LLM 的统一交互接口，支持多种后端：

- **OpenAI API**: GPT-4o 等云端模型
- **Ollama**: Qwen2.5、DeepSeek 等本地模型 (通过 OpenAI 兼容 API)

使用示例::

    from math_agent.llm import LLMClient

    # 使用 Ollama 本地模型
    client = LLMClient(
        model="qwen2.5:7b-instruct",
        base_url="http://localhost:11434/v1",
        api_key="ollama",
    )
    response = client.chat([{"role": "user", "content": "你好"}])

注意:
    LLM 在本系统中仅负责调度（分类、规划、审查）和解释（自然语言输出），
    不参与实际数学计算，正确性来自 CAS 工具和多策略验证。
"""

from math_agent.llm.client import LLMClient  # noqa: F401
