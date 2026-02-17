# 系统架构详解

本文档详细说明 Math Knowledge Agent 的系统架构设计。

---

## 1. 整体架构

Math Knowledge Agent 采用 **四层架构**，将数学推理拆分为可审计的流水线：

```
                         用户输入 (自然语言 / SymPy)
                                  │
                    ┌─────────────▼────────────────┐
                    │   理解与任务分解层              │
                    │   Router → Retriever → Planner │
                    └─────────────┬────────────────┘
                                  │ IRPlan (结构化执行计划)
                    ┌─────────────▼────────────────┐
                    │   执行与验证层                  │
                    │   Executor → Verifier → Critic │
                    └─────────────┬────────────────┘
                                  │ FinalResult (可验证对象)
                    ┌─────────────▼────────────────┐
                    │   知识与演化层                  │
                    │   KnowledgeStore + Experience  │
                    └─────────────┬────────────────┘
                                  │
                    ┌─────────────▼────────────────┐
                    │   表达与导出层                  │
                    │   CLI + HTML / LaTeX / PDF     │
                    └──────────────────────────────┘
```

---

## 2. 核心工作流

### 2.1 标准工作流 (CAS 模式)

适用于方程求解、微积分、线性代数、概率等可通过 CAS 工具精确计算的问题。

```
用户问题
    │
    ▼
┌─────────┐     ┌──────────────┐     ┌──────────┐
│ Router   │────▶│ Retriever    │────▶│ Planner  │
│ (路由器) │     │ (知识检索)   │     │ (规划器) │
└─────────┘     └──────────────┘     └────┬─────┘
  识别题型        检索历史知识              │ IRPlan
                  + Web 搜索回退           ▼
                                    ┌──────────┐
                              ┌────▶│ Executor │
                              │     │ (执行器) │
                              │     └────┬─────┘
                              │          │ StepResult[]
                              │          ▼
                              │     ┌──────────┐
                              │     │ Verifier │
                              │     │ (验证器) │
                              │     └────┬─────┘
                              │          │ VerificationRecord[]
                              │          ▼
                              │     ┌──────────┐
                              └─────│  Critic  │ ← 失败则回溯重试
                                    │ (审查器) │
                                    └────┬─────┘
                                         │
                                         ▼
                                    FinalResult
                                    (答案 + 置信度 + 验证报告)
```

### 2.2 理论推导模式

适用于证明、理论推导（如反向传播公式推导）等形式化论述型问题。

```
用户问题
    │
    ▼
┌─────────┐     检测到 PROOF 类型 + LLM 可用
│ Router   │─────────────────────────────────┐
└─────────┘                                  │
                                             ▼
                                    ┌────────────────┐
                                    │ LLM 直接推导   │
                                    │ (DERIVATION    │
                                    │  SYSTEM/USER)  │
                                    └───────┬────────┘
                                            │
                                            ▼
                                    FinalResult
                                    (推导过程 + 65% 置信度)
```

---

## 3. 模块详解

### 3.1 Router (题型路由器)

**位置**: `src/math_agent/agents/router.py`

路由器负责将自然语言问题映射为9种 `TaskType`：

| 题型 | 关键词示例 |
|------|-----------|
| EQUATION_SOLVING | 方程、solve、根、解 |
| CALCULUS | 积分、求导、极限、级数 |
| LINEAR_ALGEBRA | 矩阵、特征值、行列式 |
| PROBABILITY | 概率、期望、方差 |
| COMBINATORICS | 组合、排列、C(n,k) |
| PROOF | 证明、推导、反向传播 |
| CALCULATION | 计算、化简、展开 |
| NUMBER_THEORY | 素数、因数、模 |
| GENERAL | 未分类 |

**分类策略**:
1. 关键词匹配（60+ 中英文关键词，带优先级权重）
2. LLM 深度分类（关键词无法确定时）

### 3.2 Planner (规划器)

**位置**: `src/math_agent/agents/planner.py`

规划器根据题型生成结构化执行计划 (IRPlan)：

**LLM 规划模式**:
- 向 LLM 发送系统提示（含可用工具清单和 SymPy 语法规则）
- 获取 JSON 格式的执行计划
- 解析为 IRPlan 对象

**规则规划模式** (6 种内置策略):
- 方程求解: sympy_solve → 代入验证
- 微积分: sympy_diff/integrate/limit → 符号验证
- 计算: sympy_simplify/expand/factor
- 概率: sympy_probability/combinatorics
- 线性代数: sympy_matrix
- 默认: sympy_simplify

**失败重规划**:
- 接收失败步骤列表和审查建议
- 重新生成避开失败路径的计划

### 3.3 Executor (工具执行器)

**位置**: `src/math_agent/tools/executor.py`

执行器将 IRPlan 中的每个 IRStep 转为实际工具调用：
- 从 ToolRegistry 中查找工具函数
- 注入上下文变量（前置步骤的输出）
- 执行工具并收集输出
- 处理依赖关系（depends_on）

### 3.4 Verifier (验证器)

**位置**: `src/math_agent/verifier/verifier.py`

验证器是系统正确性的保障，采用多策略加权方案：

```python
策略权重 = {
    "substitution":          1.5,  # 代入校验
    "symbolic_equivalence":  1.5,  # 符号等价
    "random_point":          1.0,  # 随机点检验
    "bounds_check":          0.8,  # 边界检查
    "numerical_cross":       1.3,  # 数值交叉
    "formal_proof":          2.0,  # 形式化证明
}
```

**题型→策略映射**:
- 方程求解 → 代入校验 + 符号等价 + 数值交叉
- 微积分 → 符号等价 + 随机点 + 数值交叉
- 概率 → 边界检查 + 数值交叉 + 随机点
- 证明 → 随机点 + 形式化证明

### 3.5 Critic (审查器)

**位置**: `src/math_agent/agents/critic.py`

审查器对执行结果进行质量检查：

**4 项规则审查**:
1. 步骤失败检测: error 不为 None
2. 验证失败检测: 验证记录中存在未通过
3. 精度不匹配: 期望 exact 但得到 approx
4. 空结果检测: output_raw 为空

**LLM 深度审查**: 评估推理逻辑的完整性和合理性

**审查结果**:
- `needs_revision`: 是否需要修订
- `issues[]`: 发现的问题列表
- `suggestion`: 修改建议
- `revised_steps`: 建议重做的步骤

### 3.6 KnowledgeStore (知识库)

**位置**: `src/math_agent/knowledge/store.py`

```
存储结构:
~/.math_agent/knowledge/
├── index.json              # 知识条目索引
└── entries/
    ├── <uuid1>.json        # 单条知识条目
    ├── <uuid2>.json
    └── ...
```

**知识条目字段**:
- `fingerprint`: SHA256 语义指纹（标准化问题文本）
- `question`: 原始问题
- `task_type`: 题型
- `plan`: 执行计划 (IRPlan)
- `steps`: 执行结果 (StepResult[])
- `answer`: 最终答案
- `confidence`: 置信度
- `keywords`: 关键词列表
- `expressions`: 涉及的数学表达式

### 3.7 ExperienceManager (经验管理器)

**位置**: `src/math_agent/knowledge/experience.py`

**策略记录**: (题型 × 工具序列) → 成功率
**失败模式**: 原因 + 规避建议
**策略推荐**: 按成功率排序推荐最优工具组合

---

## 4. 数据流

### 4.1 核心数据类型流转

```
用户输入 (str)
    │
    ▼
MathTask (题型 + 约束)
    │
    ▼
IRPlan (结构化执行计划)
    │ [IRStep, IRStep, ...]
    ▼
StepResult[] (每步执行结果)
    │ [output + verification]
    ▼
FinalResult (最终答案)
    │ [answer + confidence + verification_summary]
    ▼
导出: HTML / LaTeX / PDF
```

### 4.2 IR 步骤示例

```json
{
  "step_id": 1,
  "description": "求解方程 x^2 - 5x + 6 = 0",
  "tool": "sympy_solve",
  "expression": "solve(x**2 - 5*x + 6, x)",
  "assumptions": {"x": "real"},
  "depends_on": [],
  "expected_precision": "exact"
}
```

---

## 5. 扩展点

### 5.1 添加新工具

1. 在 `tools/` 目录下创建新的工具函数
2. 在 `ToolName` 枚举中添加工具名
3. 在 `ToolExecutor.__init__()` 中注册工具
4. 在 `Planner` 的规则策略中添加使用场景

### 5.2 添加新验证策略

1. 在 `verifier/` 目录下创建新的验证函数
2. 在 `VerificationMethod` 枚举中添加方法名
3. 在 `Verifier` 中注册策略并配置权重
4. 在题型→策略映射中添加适用场景

### 5.3 支持新 LLM 后端

只需提供 OpenAI Chat Completions 兼容的 API 地址即可：

```yaml
# config/settings.yaml
llm:
  model: "your-model-name"
  base_url: "http://your-api:port/v1"
  api_key: "your-key"
```
