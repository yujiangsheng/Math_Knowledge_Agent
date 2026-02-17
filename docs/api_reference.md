# API 参考手册

本文档列出 Math Knowledge Agent 的主要公开 API。

---

## 1. 编排器 (Orchestrator)

### `Orchestrator`

主编排器 — 系统的核心控制器。

```python
from math_agent.orchestrator import Orchestrator, OrchestratorConfig

# 创建编排器
config = OrchestratorConfig(
    max_retries=3,          # 验证失败后最大重试次数
    max_steps=20,           # 单次解题最大步骤数
    tool_timeout=30.0,      # 单步工具执行超时（秒）
    show_verification=True, # 是否显示验证报告
    show_steps=True,        # 是否显示解题步骤
    language="zh",          # 输出语言
    enable_knowledge=True,  # 是否启用知识库
    enable_web_search=True, # 是否启用 Web 搜索
    kb_dir=None,            # 知识库路径（None = 默认）
    experience_dir=None,    # 经验库路径（None = 默认）
)

orch = Orchestrator(
    llm_client=None,         # LLMClient 实例（None = 纯规则模式）
    config=config,           # 编排器配置
    verifier_config=None,    # 验证器配置
)
```

### `Orchestrator.solve(question: str, **kwargs) -> FinalResult`

解题入口。执行完整工作流并返回结果。

```python
result = orch.solve("求解方程 x**2 - 5*x + 6 = 0")

# 返回 FinalResult 对象
print(result.answer)              # 答案字符串
print(result.confidence)          # 置信度 0.0~1.0
print(result.precision.value)     # "exact" 或 "approx"
print(result.explanation)         # 自然语言解释
print(result.retries_used)        # 使用的重试次数
print(result.verification_report())  # 验证报告
```

---

## 2. 数据模型

### `FinalResult`

最终答案 — 可验证对象。

| 属性 | 类型 | 说明 |
|------|------|------|
| `problem` | `str` | 原始题目 |
| `answer` | `str` | 最终答案 |
| `answer_latex` | `str` | LaTeX 格式答案 |
| `precision` | `PrecisionType` | 精度标注 (exact/approx) |
| `confidence` | `float` | 综合置信度 (0.0~1.0) |
| `steps` | `list[StepResult]` | 各步执行结果 |
| `verification_summary` | `list[VerificationRecord]` | 验证记录摘要 |
| `explanation` | `str` | 自然语言解释 |
| `retries_used` | `int` | 重试次数 |

### `StepResult`

单步执行结果。

| 属性 | 类型 | 说明 |
|------|------|------|
| `step_id` | `int` | 步骤序号 |
| `tool_used` | `str` | 使用的工具名 |
| `input_expr` | `str` | 输入表达式 |
| `output_raw` | `str` | 原始输出 |
| `output_latex` | `str` | LaTeX 输出 |
| `precision` | `PrecisionType` | 结果精度 |
| `error` | `str \| None` | 错误信息 |
| `verification` | `list[VerificationRecord]` | 验证记录 |
| `success` | `bool` (property) | 是否成功 |
| `verified` | `bool` (property) | 是否全部通过验证 |

### `VerificationRecord`

单条验证记录。

| 属性 | 类型 | 说明 |
|------|------|------|
| `method` | `VerificationMethod` | 验证方法 |
| `passed` | `bool` | 是否通过 |
| `detail` | `str` | 详情说明 |
| `data` | `dict` | 附加数据 |

### `IRPlan` / `IRStep`

结构化执行计划。

```python
from math_agent.models.ir import IRPlan, IRStep, ToolName, PrecisionType

plan = IRPlan(
    problem="求解 x^2 - 4 = 0",
    task_type="equation_solving",
    variables={"x": "real"},
    steps=[
        IRStep(
            step_id=1,
            description="求解方程",
            tool=ToolName.SYMPY_SOLVE,
            expression="solve(x**2 - 4, x)",
            expected_precision=PrecisionType.EXACT,
        ),
    ],
)

# 转为可读字符串（用于 LLM 上下文）
print(plan.to_prompt_str())
```

### `MathTask`

用户提交的数学任务。

```python
from math_agent.models.task import MathTask, TaskType

task = MathTask(
    question="求解方程 x^2 - 5x + 6 = 0",
    task_type=TaskType.EQUATION_SOLVING,
    constraints={"x": "real, positive"},
    require_exact=True,
)
```

---

## 3. LLM 客户端

### `LLMClient`

```python
from math_agent.llm import LLMClient

# Ollama 本地模型
client = LLMClient(
    model="qwen2.5:7b-instruct",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.1,
    max_tokens=4096,
)

# OpenAI API
client = LLMClient(model="gpt-4o", api_key="sk-...")
```

### 方法

| 方法 | 返回值 | 说明 |
|------|--------|------|
| `chat(messages, temperature, max_tokens, response_format)` | `str` | 基础聊天，返回文本 |
| `chat_json(messages, temperature)` | `dict` | JSON 模式，返回字典 |
| `chat_structured(system_prompt, user_prompt, temperature)` | `dict` | 便捷方法 |

---

## 4. 工具

### `ToolRegistry`

工具注册表（单例模式）。

```python
from math_agent.tools import ToolRegistry

registry = ToolRegistry()

# 查询已注册工具
tools = registry.list_tools()       # ['sympy_simplify', 'sympy_solve', ...]
has = registry.has("sympy_solve")    # True
info = registry.get("sympy_solve")   # ToolInfo 对象
```

### `ToolExecutor`

工具执行器。初始化时自动注册所有 20 个工具。

```python
from math_agent.tools import ToolExecutor
from math_agent.models.ir import IRPlan

executor = ToolExecutor(timeout=30)

# 执行完整计划
results = executor.execute_plan(plan)    # list[StepResult]

# 执行单步
result = executor.execute_step(step)     # StepResult
```

---

## 5. 验证器

### `Verifier`

```python
from math_agent.verifier import Verifier
from math_agent.verifier.verifier import VerificationConfig

config = VerificationConfig(
    random_points=20,           # 随机点数量
    numerical_tolerance=1e-10,  # 数值容差
    high_precision_dps=50,      # 高精度小数位
    enable_substitution=True,   # 启用代入校验
    enable_symbolic=True,       # 启用符号等价
    enable_random_point=True,   # 启用随机点
    enable_bounds=True,         # 启用边界检查
    enable_numerical_cross=True,# 启用数值交叉
)

verifier = Verifier(config)

# 验证执行结果
records, confidence = verifier.verify(
    task=math_task,
    plan=ir_plan,
    step_results=results,
)
```

---

## 6. 知识库

### `KnowledgeStore`

```python
from math_agent.knowledge import KnowledgeStore

store = KnowledgeStore(base_dir="~/.math_agent/knowledge")

# 存储知识
entry = store.store(
    question="求解 x^2 = 4",
    task_type="equation_solving",
    answer="[-2, 2]",
    confidence=0.95,
    plan=plan,
    steps=results,
)

# 检索知识
entries = store.search(query="方程求解")
entries = store.search_by_type("equation_solving")
entries = store.search_by_keyword("方程")
```

### `ExperienceManager`

```python
from math_agent.knowledge import ExperienceManager

exp_mgr = ExperienceManager(base_dir="~/.math_agent/experience")

# 记录成功经验
exp_mgr.record_success(
    task_type="equation_solving",
    tool_sequence=["sympy_solve"],
)

# 记录失败模式
exp_mgr.record_failure(
    task_type="equation_solving",
    tool_sequence=["numerical_nsolve"],
    reason="非多项式方程",
)

# 获取策略推荐
recommendations = exp_mgr.recommend("equation_solving")
```

---

## 7. 导出

### HTML 导出

```python
from math_agent.export import export_html

path = export_html(result, "output/result.html")
# 返回实际输出路径
```

### LaTeX 导出

```python
from math_agent.export import export_latex

path = export_latex(result, "output/result.tex")
```

### PDF 导出

```python
from math_agent.export import export_pdf

# keep_tex=True 保留 .tex 源文件，否则编译后删除
path = export_pdf(result, "output/result.pdf", keep_tex=True)
# 返回 PDF 路径，或 None（编译失败时）
```

---

## 8. 配置加载

```python
from math_agent.config import (
    load_config,
    get_orchestrator_config,
    get_verifier_config,
    get_llm_kwargs,
)

# 加载 YAML 配置
raw = load_config("config/settings.yaml")

# 构建各模块配置
orch_config = get_orchestrator_config(raw)
verifier_config = get_verifier_config(raw)
llm_kwargs = get_llm_kwargs(raw)

# llm_kwargs 包含: model, temperature, max_tokens, base_url, api_key
```

---

## 9. 枚举类型速查

### `TaskType` — 题型分类

| 值 | 含义 |
|----|------|
| `calculation` | 计算/化简 |
| `equation_solving` | 方程求解 |
| `proof` | 证明/推导 |
| `combinatorics` | 组合计数 |
| `probability` | 概率统计 |
| `calculus` | 微积分 |
| `linear_algebra` | 线性代数 |
| `number_theory` | 数论 |
| `general` | 通用 |

### `ToolName` — 工具名

| 值 | 引擎 |
|----|------|
| `sympy_simplify` ~ `sympy_custom` | SymPy CAS (14 个) |
| `numerical_eval` ~ `numerical_monte_carlo` | mpmath/NumPy (4 个) |
| `lean_verify`, `lean_check` | Lean 4 (2 个) |

### `PrecisionType` — 精度

| 值 | 含义 | 示例 |
|----|------|------|
| `exact` | 精确解 | 2/3, √5, [2, 3] |
| `approx` | 近似值 | 3.14159265... |

### `VerificationMethod` — 验证方法

| 值 | 含义 |
|----|------|
| `substitution` | 代入校验 |
| `symbolic_equivalence` | 符号等价 |
| `random_point` | 随机点检验 |
| `bounds_check` | 边界检查 |
| `numerical_cross` | 数值交叉验证 |
| `formal_proof` | 形式化证明 |
| `none` | 未验证 |
