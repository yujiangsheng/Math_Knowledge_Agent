# Math Knowledge Agent

<p align="center">
  <strong>可验证（Verifiable）· 可追溯（Traceable）· 可控（Controllable）的数学推理工作流系统</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-≥3.10-blue" alt="Python"/>
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License"/>
  <img src="https://img.shields.io/badge/tests-112_passed-brightgreen" alt="Tests"/>
  <img src="https://img.shields.io/badge/CAS-SymPy-orange" alt="SymPy"/>
  <img src="https://img.shields.io/badge/LLM-OpenAI%20%7C%20Ollama-purple" alt="LLM"/>
</p>

---

## 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [架构概览](#架构概览)
- [快速开始](#快速开始)
- [用法示例](#用法示例)
- [导出功能](#导出功能)
- [工具清单](#工具清单)
- [智能体技能清单](#智能体技能清单)
- [验证策略](#验证策略)
- [知识库与演化学习](#知识库与演化学习)
- [配置说明](#配置说明)
- [项目结构](#项目结构)
- [常见问题](#常见问题)
- [设计要点](#设计要点)
- [运行测试](#运行测试)
- [License](#license)

---

## 项目简介

**Math Knowledge Agent** 是一个基于多智能体协作的数学推理系统，核心理念是：

> **LLM 只做调度与解释，正确性来自外部可验证工具。**

系统将数学问题拆解为结构化中间表示（IR），通过 SymPy CAS 引擎精确计算，再经过多策略验证确保结果正确。同时支持本地知识积累与经验演化，让系统越用越聪明。

### 适合什么人？

- 🎓 需要**可验证**数学推导的研究者和学生
- 🔬 需要**可复现**计算过程的科研人员
- 🏗️ 想构建**可控**数学 Agent 的开发者
- 📝 需要精确数学结果且能导出为 PDF / HTML 的用户

---

## 核心特性

| 特性 | 说明 |
|------|------|
| 🔧 **20 种数学工具** | 14 个 CAS 工具 (SymPy) + 4 个数值工具 (mpmath/NumPy) + 2 个形式化验证工具 (Lean 4) |
| ✅ **5 种验证策略** | 代入校验、符号等价、随机点检验、边界检查、数值交叉验证 |
| 🧠 **多智能体协作** | Router (路由) → Planner (规划) → Executor (执行) → Verifier (验证) → Critic (审查) |
| 📚 **知识积累** | 本地持久化知识库 + 语义指纹去重 + 经验演化学习 |
| 🔍 **RAG + Web 回退** | 本地知识检索 + DuckDuckGo/Google 搜索补充 |
| 🤖 **LLM 灵活对接** | 支持 OpenAI API / Ollama 本地模型 / 纯规则模式（无需 LLM） |
| 📄 **多格式导出** | HTML (MathJax) / LaTeX / PDF (XeLaTeX 中文支持) |
| 🔄 **自动回溯** | 验证失败时自动换策略重试，Critic 审查质量 |
| 📐 **理论推导** | 支持 LLM 直接推导模式处理反向传播、证明等理论问题 |

---

## 架构概览

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         Orchestrator (编排器)                                │
│  ┌──────────┐  ┌───────────┐  ┌──────────┐  ┌──────────┐  ┌─────────────┐  │
│  │  Router   │→│ Retriever │→│ Planner  │→│ Executor │→│  Verifier   │  │
│  │ (路由器)  │  │ (RAG检索) │  │ (规划器) │  │ (执行器) │  │  (验证器)   │  │
│  └──────────┘  └───────────┘  └──────────┘  └──────────┘  └─────────────┘  │
│       ↑                           ↑              ↓      ↓                   │
│       │          ┌────────────┐   │         ┌──────────┐ ┌──────────────┐   │
│       │          │  Web Search│   └─────────│  Critic  │ │ Knowledge   │   │
│       │          │  (搜索回退)│  (回溯重试)  │ (审查器) │ │ Store (知识) │   │
│       │          └────────────┘             └──────────┘ └──────────────┘   │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │                    LLM (调度 + 解释)                                   │  │
│  │  "不直接相信自己算的，正确性来自外部可验证工具"                          │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │             Knowledge & Experience (知识库 + 经验库)                    │  │
│  │  本地持久化 · 语义去重 · 策略推荐 · 演化学习                           │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │             Export (导出层)                                             │  │
│  │  HTML (MathJax) · LaTeX (ctex/amsmath) · PDF (XeLaTeX)                │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 四层架构

| 层 | 职责 | 组件 |
|---|---|---|
| **理解与任务分解层** | 识别题型、检索知识、生成解题计划 | Router, Retriever, Planner, LLM |
| **执行与验证层** | 工具调用、正确性验证、形式化证明 | Executor, CAS (SymPy), Lean 4, 数值库, Verifier |
| **知识与演化层** | 知识存储、经验学习、Web 搜索回退 | KnowledgeStore, ExperienceManager, WebSearch |
| **表达与导出层** | 自然语言输出、多格式导出、置信度说明 | Explainer, CLI, HTML/LaTeX/PDF Exporter |

### 核心设计原则

1. **LLM 只做调度+解释**，正确性来自外部可验证工具
2. **结构化中间表示 (IR)**：所有步骤转为可审计、可复现的执行计划
3. **区分精确与近似**：每个结果标注 `exact` / `approx`
4. **答案即可验证对象**：每个答案附带验证方式与结果
5. **失败可回溯**：验证失败时自动换策略重试
6. **知识演化**：每次解题自动积累知识与经验（语义去重）
7. **RAG + Web 回退**：本地知识不足时检索互联网补充

---

## 快速开始

### 环境要求

- **Python** ≥ 3.10
- **可选**: [Ollama](https://ollama.ai/) 本地 LLM 或 OpenAI API Key
- **可选**: [MacTeX](https://www.tug.org/mactex/) / TeX Live（PDF 导出）
- **可选**: [Lean 4](https://leanprover.github.io/)（形式化证明）

### 安装

```bash
# 克隆项目
git clone https://github.com/jiangshengyu/Math_Knowledge_Agent.git
cd Math_Knowledge_Agent

# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

# 安装依赖
pip install -e .
# 或
pip install -r requirements.txt
```

### 配置 LLM 后端

#### 方式一：使用 Ollama 本地模型（推荐，免费）

```bash
# 安装 Ollama: https://ollama.ai/
# 拉取模型
ollama pull qwen2.5:7b-instruct

# config/settings.yaml 中已默认配置 Ollama，直接运行即可
python -m math_agent "求解方程 x**2 - 5*x + 6 = 0"
```

#### 方式二：使用 OpenAI API

```bash
# 修改 config/settings.yaml:
#   llm:
#     provider: "openai"
#     model: "gpt-4o"
#     base_url: null
#     api_key: null

export OPENAI_API_KEY="your-key"
python -m math_agent "计算 integrate(sin(x)**2, x)"
```

#### 方式三：纯规则模式（无需任何 LLM）

```bash
# 完全不需要 LLM API，使用内置规则引擎 + CAS 工具
python -m math_agent --no-llm "计算 integrate(x**2, x)"
```

### 可选组件安装

```bash
# Web 搜索支持（DuckDuckGo）
pip install duckduckgo-search

# Lean 4 形式化证明（macOS/Linux）
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh

# PDF 导出需要 TeX 发行版
# macOS: brew install --cask mactex  或去 https://www.tug.org/mactex/ 下载
# Ubuntu: sudo apt install texlive-xetex texlive-lang-chinese
```

---

## 用法示例

### 1. 基础命令行用法

```bash
# 单次查询
python -m math_agent "求解方程 x**2 - 5*x + 6 = 0"

# 交互模式
python -m math_agent --interactive
# 或简写
python -m math_agent -i

# 显示详细日志
python -m math_agent -v "计算 limit(sin(x)/x, x, 0)"

# 纯 CAS 模式（无需 LLM）
python -m math_agent --no-llm -i
```

### 2. 方程求解

```bash
python -m math_agent "解方程组 2x + 3y = 7, x - y = 1"
```

输出示例：
```
┌──────── 最终答案 ────────┐
│ {x: 5/2, y: 2/3}        │
│ 精度: 精确 | 置信度: 95% │
└──────────────────────────┘

## 验证报告
- [substitution] ✅ 通过: 解代入原方程验证成功
- [symbolic_equivalence] ✅ 通过: simplify(lhs - rhs) = 0
综合置信度: 95%
```

### 3. 微积分

```bash
python -m math_agent "计算不定积分 integrate(x * sin(x), x)"
python -m math_agent "求极限 limit((1 + 1/n)**n, n, oo)"
python -m math_agent "求 f(x) = x^3 * e^x 的导数"
```

### 4. 概率与组合

```bash
python -m math_agent "从 52 张牌中抽 5 张，恰好有 2 张 A 的概率"
python -m math_agent "C(10,3) * P(7,4) = ?"
```

### 5. 线性代数

```bash
python -m math_agent "求矩阵 [[1,2],[3,4]] 的特征值和特征向量"
python -m math_agent "计算矩阵 [[1,2,3],[4,5,6],[7,8,9]] 的行列式"
```

### 6. 理论推导（LLM 直接模式）

```bash
# 适合证明、推导等形式化论述型问题
python -m math_agent "推导反向传播算法在矩阵形式下的梯度公式"
python -m math_agent "证明 e^(iπ) + 1 = 0"
```

### 7. 导出结果

```bash
# 导出为 HTML
python -m math_agent "求解 x^2 - 4 = 0" --export-html output/result.html

# 导出为 PDF
python -m math_agent "求极限 limit(sin(x)/x, x, 0)" --export-pdf output/result.pdf

# 导出为 LaTeX
python -m math_agent "求解 x^2 = 4" --export-latex output/result.tex
```

### 8. 交互模式中切换导出

```bash
python -m math_agent -i

>>> 求解 x^2 - 4 = 0
# ... 显示结果 ...

>>> :html       # 切换为 HTML 导出（后续结果自动导出）
>>> :pdf        # 切换为 PDF 导出
>>> :off        # 关闭导出
>>> :quit       # 退出
```

### 9. Python API 调用

```python
from math_agent.config import (
    load_config, get_orchestrator_config,
    get_verifier_config, get_llm_kwargs,
)
from math_agent.llm.client import LLMClient
from math_agent.orchestrator import Orchestrator
from math_agent.export import export_html, export_pdf

# 加载配置
raw = load_config()
config = get_orchestrator_config(raw)
verifier_config = get_verifier_config(raw)

# 创建 LLM 客户端（可选，也可传 None 使用纯规则模式）
llm_kwargs = get_llm_kwargs(raw)
llm = LLMClient(**llm_kwargs)

# 创建编排器并解题
orch = Orchestrator(llm_client=llm, config=config, verifier_config=verifier_config)
result = orch.solve("求解方程 x^2 - 5x + 6 = 0")

# 查看结果
print(f"答案: {result.answer}")        # {x: 2} 或 {x: 3}
print(f"置信度: {result.confidence:.0%}")  # 95%
print(f"精度: {result.precision.value}")  # exact
print(result.verification_report())

# 导出结果
export_html(result, "output/result.html")
export_pdf(result, "output/result.pdf")
```

### 10. 运行示例脚本

```bash
# 8 个功能演示（纯 CAS 模式，无需 LLM）
python examples/demo.py

# 反向传播矩阵推导（10 步 CAS 符号计算）
python examples/backprop_matrix.py

# 快速入门示例
python examples/quick_start.py
```

---

## 导出功能

系统支持将完整推理过程（含步骤、验证、解释）导出为多种格式：

### HTML 导出

- 自适应浅色/深色主题
- MathJax CDN 数学公式渲染
- 完整的解题步骤与验证报告
- 支持打印样式

### LaTeX 导出

- `ctex` 宏包中文字体支持
- `amsmath` / `amssymb` 专业数学排版
- `tcolorbox` 彩色信息框
- 可直接编译的独立 `.tex` 文件

### PDF 导出

- 自动检测 XeLaTeX / pdfLaTeX 编译器
- 支持 macOS (MacTeX) / Linux (TeX Live) / Windows (MiKTeX)
- 编译后自动清理 20 种中间文件（`.aux`, `.log`, `.out` 等）
- 编译失败时自动保留 `.tex` 源文件

---

## 工具清单

### CAS 工具 (SymPy) — 精确符号计算

| 工具名 | 功能 | 示例 |
|--------|------|------|
| `sympy_simplify` | 化简表达式 | `simplify(sin(x)**2 + cos(x)**2)` → `1` |
| `sympy_solve` | 方程/方程组求解 | `solve(x**2 - 4, x)` → `[-2, 2]` |
| `sympy_integrate` | 定/不定积分 | `integrate(x**2, x)` → `x³/3` |
| `sympy_diff` | 求导 | `diff(sin(x), x)` → `cos(x)` |
| `sympy_limit` | 极限 | `limit(sin(x)/x, x, 0)` → `1` |
| `sympy_series` | 级数展开 | `series(exp(x), x, 0, 5)` |
| `sympy_factor` | 因式分解 | `factor(x**2 - 4)` → `(x-2)(x+2)` |
| `sympy_expand` | 展开 | `expand((x+1)**3)` |
| `sympy_matrix` | 矩阵运算 | 特征值、行列式、逆矩阵等 |
| `sympy_summation` | 级数求和 | `Sum(1/n**2, (n, 1, oo))` → `π²/6` |
| `sympy_product` | 连乘积 | `Product(n, (n, 1, 10))` → `3628800` |
| `sympy_combinatorics` | 组合计数 | `C(10, 3)` → `120` |
| `sympy_probability` | 概率分布 | 离散/连续分布概率计算 |
| `sympy_custom` | 自定义代码 | 支持多行 Python/SymPy 代码执行 |

### 数值工具 (mpmath/NumPy) — 高精度数值计算

| 工具名 | 功能 | 说明 |
|--------|------|------|
| `numerical_eval` | 高精度求值 | 任意精度浮点计算 (mpmath) |
| `numerical_nsolve` | 数值求根 | Newton 法求近似根 |
| `numerical_nintegrate` | 数值积分 | 高精度自适应数值积分 |
| `numerical_monte_carlo` | 蒙特卡洛仿真 | 随机抽样估算 |

### 形式化验证工具 (Lean 4)

| 工具名 | 功能 | 说明 |
|--------|------|------|
| `lean_verify` | 形式化验证 | 将命题转为 Lean 4 代码并编译验证 |
| `lean_check` | 类型检查 | 检查表达式类型正确性 |

---

## 智能体技能清单

| 智能体 | 角色 | 核心技能 |
|--------|------|----------|
| **Router** | 题型路由器 | 60+ 关键词快分类、优先级权重、LLM 深度分类 |
| **Planner** | 解题规划器 | LLM 规划、6 种规则策略、经验增强规划、失败重规划 |
| **Executor** | 工具执行器 | IR → 工具调用、安全约束、依赖执行、精度校验 |
| **Verifier** | 正确性验证器 | 5 种验证策略、加权置信度、题型自适应策略选择 |
| **Critic** | 质量审查器 | 4 项规则审查、LLM 深度审查、回溯建议、步骤修订 |
| **KnowledgeStore** | 知识存储器 | 持久化存储、语义去重、多维检索、访问追踪 |
| **ExperienceManager** | 经验管理器 | 策略学习、失败模式记录、策略推荐、演化学习 |
| **KnowledgeRetriever** | RAG 检索器 | 多源检索、上下文构建、充分性评估、Web 回退决策 |
| **WebSearchFallback** | Web 搜索器 | DuckDuckGo / Google、数学过滤、结果缓存 |

---

## 验证策略

| 策略 | 适用场景 | 说明 | 权重 |
|------|----------|------|------|
| **代入校验** | 方程求解 | 解代回原方程检查是否成立 | 1.5 |
| **符号等价** | 化简/展开 | `simplify(lhs - rhs) == 0` | 1.5 |
| **随机点检验** | 恒等式/证明 | 随机取 20 个点数值比较 | 1.0 |
| **边界检查** | 概率/方差 | P ∈ [0,1]、Var ≥ 0、维度匹配 | 0.8 |
| **数值交叉验证** | 通用 | SymPy 结果 vs mpmath 高精度比对 | 1.3 |
| **形式化证明** | 定理/恒等式 | Lean 4 + Mathlib 形式化验证 | 2.0 |

---

## 知识库与演化学习

系统支持**知识积累与演化学习**，让智能体越用越聪明：

### 工作机制

1. **解题后自动存储** — 已验证的解法存入本地知识库 (`~/.math_agent/knowledge/`)
2. **语义指纹去重** — 标准化问题文本后做 SHA256 指纹，避免重复存储
3. **经验追踪** — 记录每种策略的成功率，推荐最优工具组合
4. **失败模式学习** — 记录失败原因并给出避坑建议
5. **知识检索优先** — 新问题先查本地知识库，找到高置信度历史解法则直接复用

### 检索流程

```
新问题 → 本地知识库检索 → 充足？ ─是→ 注入 Planner 上下文
                             └─否→ Web 搜索 (DuckDuckGo/Google)
                                         → 注入 Planner 上下文
```

---

## 配置说明

配置文件位于 `config/settings.yaml`，主要配置项：

```yaml
# ── LLM 配置 ──────────────────────────────────────────
llm:
  provider: "local"                         # "local" (Ollama) 或 "openai"
  model: "qwen2.5:7b-instruct"             # 模型名称
  base_url: "http://localhost:11434/v1"     # API 地址（Ollama 默认端口 11434）
  api_key: "ollama"                         # API Key（Ollama 可填任意值）
  temperature: 0.1                          # 生成温度（越低越确定）
  max_tokens: 4096                          # 单次最大生成 token 数

# ── 智能体配置 ────────────────────────────────────────
agent:
  max_retries: 3                            # 验证失败后最大重试次数
  max_steps: 20                             # 单次解题最大步骤数
  tool_timeout: 30                          # 单步工具执行超时（秒）

# ── 验证器配置 ────────────────────────────────────────
verifier:
  random_points: 20                         # 随机点检验采样数
  numerical_tolerance: 1e-10                # 数值比对容差
  high_precision_dps: 50                    # mpmath 高精度小数位数
  strategies:                               # 各验证策略开关
    substitution: true
    symbolic_equivalence: true
    random_point: true
    bounds_check: true
    numerical_cross: true

# ── 知识库配置 ────────────────────────────────────────
knowledge:
  enabled: true                             # 是否启用知识积累
  kb_dir: null                              # 知识库路径（null = ~/.math_agent/knowledge/）
  experience_dir: null                      # 经验库路径（null = ~/.math_agent/experience/）
  min_store_confidence: 0.3                 # 最低存储置信度阈值

# ── RAG 检索配置 ──────────────────────────────────────
rag:
  enabled: true                             # 是否启用 RAG 检索
  sufficiency_threshold: 0.5                # 充分性阈值（低于此值触发 Web 搜索）
  web_search_provider: "duckduckgo"         # 搜索引擎（duckduckgo / google）

# ── 输出配置 ──────────────────────────────────────────
output:
  show_verification: true                   # 是否显示验证报告
  show_steps: true                          # 是否显示解题步骤
  language: "zh"                            # 输出语言
```

---

## 项目结构

```
Math_Knowledge_Agent/
├── config/
│   └── settings.yaml               # 全局配置（LLM / 验证器 / 知识库 / RAG）
├── src/math_agent/
│   ├── __init__.py                  # 包入口 — 版本号定义
│   ├── __main__.py                  # python -m math_agent 入口
│   ├── config.py                    # 配置加载器 — YAML → 类型安全配置对象
│   ├── main.py                      # CLI 入口 — argparse + Rich 终端输出
│   ├── orchestrator.py              # 主编排器 — 全流程串联 + 回溯重试 + 知识积累
│   ├── models/                      # 📦 数据模型层
│   │   ├── ir.py                    #   结构化中间表示 (IR) — 20 种工具枚举
│   │   ├── task.py                  #   任务类型定义 — 9 种数学题型
│   │   └── result.py                #   结果模型 — 答案即可验证对象
│   ├── agents/                      # 🤖 智能体层
│   │   ├── router.py                #   题型路由器 — 60+ 关键词 + LLM 分类
│   │   ├── planner.py               #   规划器 — LLM + 6 种规则策略
│   │   └── critic.py                #   审查器 — 4 项规则 + LLM 深度审查
│   ├── tools/                       # 🔧 工具层
│   │   ├── registry.py              #   工具注册表（单例模式）
│   │   ├── cas_tool.py              #   SymPy CAS 工具（14 个）
│   │   ├── numerical_tool.py        #   数值工具（4 个，mpmath/NumPy）
│   │   ├── lean_tool.py             #   Lean 4 形式化验证（2 个）
│   │   └── executor.py              #   工具执行器 — IR → 工具调用
│   ├── verifier/                    # ✅ 验证层（数学系统的灵魂）
│   │   ├── verifier.py              #   验证器主模块 — 5 策略 + 加权置信度
│   │   ├── substitution.py          #   代入校验策略
│   │   ├── symbolic.py              #   符号等价校验策略
│   │   ├── numerical.py             #   数值交叉验证 + 随机点检验
│   │   └── bounds.py                #   边界与维度检查策略
│   ├── knowledge/                   # 📚 知识层
│   │   ├── store.py                 #   知识库 — 持久化 + 语义去重 + 多维检索
│   │   └── experience.py            #   经验管理器 — 策略学习 + 失败模式 + 演化
│   ├── rag/                         # 🔍 RAG 检索层
│   │   ├── retriever.py             #   多源检索器 — 上下文构建 + 充分性评估
│   │   └── web_search.py            #   Web 搜索回退 — DDG/Google + 本地缓存
│   ├── llm/                         # 🤖 LLM 集成层
│   │   ├── client.py                #   LLM 客户端 — OpenAI 兼容 + 自动重试
│   │   └── prompts.py               #   提示词模板（路由/规划/审查/解释/推导）
│   └── export/                      # 📄 导出层
│       ├── html_exporter.py         #   HTML 导出 — MathJax + 响应式主题
│       └── latex_exporter.py        #   LaTeX/PDF — ctex + XeLaTeX 编译
├── tests/                           # 🧪 测试套件（112 项测试）
│   ├── test_tools.py                #   工具测试（14 CAS + 4 数值 = 18 项）
│   ├── test_verifier.py             #   验证器测试（15 项）
│   ├── test_orchestrator.py         #   路由器 + 编排器测试（10 项）
│   ├── test_knowledge.py            #   知识库 + 经验管理测试（16 项）
│   ├── test_rag_lean.py             #   RAG 检索 + Lean 测试（13 项）
│   └── test_export.py               #   HTML/LaTeX/PDF 导出测试（44 项）
├── examples/                        # 📖 示例脚本
│   ├── demo.py                      #   8 个功能演示（纯 CAS，无需 LLM）
│   ├── backprop_matrix.py           #   反向传播矩阵推导（10 步 CAS 计算）
│   └── quick_start.py               #   快速入门示例
├── output/                          # 📁 导出结果输出目录
├── docs/                            # 📖 详细文档
│   ├── architecture.md              #   系统架构详解
│   └── api_reference.md             #   API 参考手册
├── pyproject.toml                   # 项目元数据 & 构建配置
├── requirements.txt                 # pip 依赖清单
├── LICENSE                          # MIT License
├── CHANGELOG.md                     # 版本变更记录
└── README.md                        # 本文件
```

---

## 常见问题

### Q: 不配置 LLM 也能用吗？

**可以。** 使用 `--no-llm` 参数启动纯规则模式。系统内置 6 种规则策略模板，可直接处理方程求解、微积分、概率等常见题型。LLM 在本系统中只负责调度和解释，不参与实际计算。

### Q: 推荐什么 LLM 模型？

| 方案 | 模型 | 说明 |
|------|------|------|
| **本地免费** | Ollama + `qwen2.5:7b-instruct` | 4.7 GB，推荐入门 |
| **本地更强** | Ollama + `qwen2.5:32b-instruct` | 更强推理能力 |
| **云端最佳** | OpenAI `gpt-4o` | 效果最好，需付费 |

### Q: PDF 导出失败怎么办？

需要安装 TeX 发行版。系统会自动检测：
- **macOS**: MacTeX 安装后自动检测 `/Library/TeX/texbin/xelatex`
- **Linux**: `sudo apt install texlive-xetex texlive-lang-chinese`
- **Windows**: 安装 [MiKTeX](https://miktex.org/)

编译失败时系统会自动保留 `.tex` 源文件，可手动编译调试。

### Q: 数学公式输入格式？

支持 SymPy 语法和自然语言混合输入：
```
# SymPy 语法
solve(x**2 - 4, x)
integrate(sin(x), x)

# 自然语言
求解方程 x^2 - 4 = 0
计算 sin(x) 的不定积分

# 中英混合
求 matrix [[1,2],[3,4]] 的行列式
```

### Q: 知识库数据存在哪里？

默认路径为 `~/.math_agent/knowledge/` 和 `~/.math_agent/experience/`，JSON 格式持久化。可在 `config/settings.yaml` 的 `knowledge.kb_dir` 和 `knowledge.experience_dir` 中自定义。

---

## 设计要点

### 避免的常见坑

| 问题 | 解决方案 |
|------|----------|
| ❌ 把浮点结果当精确结论 | ✅ 每个结果标注 `exact` / `approx` |
| ❌ 漏掉解的条件（如 sqrt 引入伪解） | ✅ 代入校验 + 符号等价 + 随机点检验 |
| ❌ 符号等价判断不严（缺域约束） | ✅ 域约束显式声明在 IR 的 `assumptions` 中 |
| ❌ 证明用"看起来对"的叙述 | ✅ 所有答案附带可执行验证记录 |
| ❌ 一次错误就输出"自信的错" | ✅ Critic + Replan 实现自动回溯重试 |

---

## 运行测试

```bash
# 运行全部测试（112 项）
pytest tests/ -v

# 快速模式
pytest tests/ -q

# 按模块运行
pytest tests/test_tools.py -v        # 工具测试
pytest tests/test_verifier.py -v     # 验证器测试
pytest tests/test_export.py -v       # 导出测试
pytest tests/test_knowledge.py -v    # 知识库测试
pytest tests/test_rag_lean.py -v     # RAG + Lean 测试
pytest tests/test_orchestrator.py -v # 编排器测试
```

---

## License

MIT License © [Jiangsheng Yu](https://github.com/jiangshengyu)

## 作者

**Jiangsheng Yu** — 作者 & 维护者
