"""
LLM 客户端 — 大语言模型调用抽象层

本模块封装了与 LLM 的所有交互，支持多种后端：
- OpenAI API (GPT-4o 等)
- Ollama 本地模型 (通过 OpenAI 兼容 API)
- 任何兼容 OpenAI Chat Completions 格式的 API

功能:
    - :meth:`chat`: 基础聊天接口，返回文本
    - :meth:`chat_json`: JSON 模式聊天，返回解析后的字典
    - :meth:`chat_structured`: 便捷方法（system + user → JSON）

可靠性:
    - 使用 tenacity 自动重试（3 次，指数退避）
    - JSON 解析失败时尝试从 Markdown 代码块中提取

注意:
    在本系统中 LLM 只负责调度和解释，不参与实际计算。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class LLMClient:
    """
    LLM 客户端

    负责与大模型通信，返回结构化输出。
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.1,
        max_tokens: int = 4096,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """发送聊天请求，返回文本响应"""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature or self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if response_format:
            kwargs["response_format"] = response_format

        response = self._client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        logger.debug("LLM response (%d chars): %s...", len(content), content[:200])
        return content

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """发送聊天请求，返回 JSON 对象"""
        raw = self.chat(
            messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        # Try to extract JSON from response
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Try to find JSON block in markdown
            import re
            match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
            if match:
                return json.loads(match.group(1))
            raise ValueError(f"Failed to parse JSON from LLM response: {raw[:500]}")

    def chat_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """便捷方法：system + user 消息，返回 JSON"""
        return self.chat_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
