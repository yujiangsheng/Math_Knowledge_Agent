"""
配置加载器 (Config Loader)

从 YAML 配置文件加载系统参数，并构建类型安全的配置对象。

配置文件:
    默认路径为 ``config/settings.yaml``，包含以下配置段：
    - ``llm``: LLM 模型、API 地址、温度等
    - ``agent``: 最大重试次数、步骤上限、超时时间
    - ``verifier``: 验证策略开关、随机点数、数值容差
    - ``knowledge``: 知识库启用与存储路径
    - ``rag``: RAG 检索与 Web 搜索配置
    - ``output``: 输出语言、显示选项

主要函数:
    - :func:`load_config`: 加载 YAML 配置文件
    - :func:`get_orchestrator_config`: 构建编排器配置
    - :func:`get_verifier_config`: 构建验证器配置
    - :func:`get_llm_kwargs`: 提取 LLM 客户端参数
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from math_agent.orchestrator import OrchestratorConfig
from math_agent.verifier.verifier import VerificationConfig

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "settings.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """加载 YAML 配置文件"""
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_orchestrator_config(raw: dict[str, Any] | None = None) -> OrchestratorConfig:
    """从原始配置构建 OrchestratorConfig"""
    raw = raw or {}
    agent = raw.get("agent", {})
    output = raw.get("output", {})
    knowledge = raw.get("knowledge", {})
    rag = raw.get("rag", {})
    return OrchestratorConfig(
        max_retries=agent.get("max_retries", 3),
        max_steps=agent.get("max_steps", 20),
        tool_timeout=agent.get("tool_timeout", 30),
        show_verification=output.get("show_verification", True),
        show_steps=output.get("show_steps", True),
        language=output.get("language", "zh"),
        enable_knowledge=knowledge.get("enabled", True),
        enable_web_search=rag.get("enabled", True),
        kb_dir=knowledge.get("kb_dir"),
        experience_dir=knowledge.get("experience_dir"),
    )


def get_verifier_config(raw: dict[str, Any] | None = None) -> VerificationConfig:
    """从原始配置构建 VerificationConfig"""
    raw = raw or {}
    v = raw.get("verifier", {})
    strategies = v.get("strategies", {})
    return VerificationConfig(
        random_points=v.get("random_points", 20),
        numerical_tolerance=v.get("numerical_tolerance", 1e-10),
        high_precision_dps=v.get("high_precision_dps", 50),
        enable_substitution=strategies.get("substitution", True),
        enable_symbolic=strategies.get("symbolic_equivalence", True),
        enable_random_point=strategies.get("random_point", True),
        enable_bounds=strategies.get("bounds_check", True),
        enable_numerical_cross=strategies.get("numerical_cross", True),
    )


def get_llm_kwargs(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """从原始配置提取 LLM 参数"""
    raw = raw or {}
    llm = raw.get("llm", {})
    kwargs: dict[str, Any] = {
        "model": llm.get("model", "gpt-4o"),
        "temperature": llm.get("temperature", 0.1),
        "max_tokens": llm.get("max_tokens", 4096),
    }
    if llm.get("base_url"):
        kwargs["base_url"] = llm["base_url"]
    if llm.get("api_key"):
        kwargs["api_key"] = llm["api_key"]
    return kwargs
