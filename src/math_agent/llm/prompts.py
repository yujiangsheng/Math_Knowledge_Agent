"""
Prompt Templates — 提示词模板

所有与 LLM 交互的提示词集中管理，便于版本控制与 A/B 测试。

提示词清单:
─────────────────────────────────────────────────────
  ROUTER_SYSTEM / ROUTER_USER      — 题型分类器 (JSON 输出)
  PLANNER_SYSTEM / PLANNER_USER    — 解题规划器 (JSON 数组输出)
  CRITIC_SYSTEM / CRITIC_USER      — 结果审查器 (JSON 输出)
  DERIVATION_SYSTEM / DERIVATION_USER — LLM 直接推导模式 (自然语言输出)

设计原则:
  - 所有 Prompt 使用中文系统指令 + 中英双语技术术语
  - 严格要求 JSON 输出格式，便于解析
  - 包含 few-shot 示例 (在 SYSTEM 中)
  - 字段约束以注释形式嵌入 JSON schema
"""

from __future__ import annotations

# ── Task Router Prompt ──────────────────────────────────────────

ROUTER_SYSTEM = """你是一个数学题型分类器。分析用户的数学问题，返回以下 JSON：

{
  "task_type": "...",  // 必须是以下之一: calculation, equation_solving, proof, combinatorics, probability, calculus, linear_algebra, number_theory, general
  "confidence": 0.95,  // 分类置信度 0~1
  "reasoning": "..."   // 简要说明分类理由
}

题型说明：
- calculation: 数值计算、表达式化简、因式分解
- equation_solving: 方程或方程组求解
- proof: 数学证明、恒等式证明
- combinatorics: 排列组合、计数
- probability: 概率、统计
- calculus: 微积分（求导、积分、极限、级数）
- linear_algebra: 线性代数（矩阵、向量、特征值）
- number_theory: 数论
- general: 其他
"""

ROUTER_USER = """请分类以下数学问题：

{question}"""

# ── Planner Prompt ──────────────────────────────────────────────

PLANNER_SYSTEM = """你是一个数学解题规划器。根据用户的数学问题，生成结构化的解题计划。

## 可用工具
{tools_list}

## 输出格式
返回以下 JSON（严格遵守格式）：

{{
  "problem": "原始题目",
  "task_type": "题型",
  "variables": {{"x": "实数", "n": "正整数"}},
  "steps": [
    {{
      "step_id": 1,
      "description": "化简表达式",
      "tool": "sympy_simplify",
      "expression": "x**2 + 2*x + 1",
      "assumptions": {{"var": "x"}},
      "depends_on": [],
      "expected_precision": "exact"
    }},
    {{
      "step_id": 2,
      "description": "验证结果",
      "tool": "sympy_simplify",
      "expression": "(x+1)**2 - (x**2 + 2*x + 1)",
      "assumptions": {{}},
      "depends_on": [1],
      "expected_precision": "exact"
    }}
  ],
  "stop_condition": "所有步骤完成且验证通过"
}}

## 规则
1. **先计划后执行**：先产出完整计划，不要跳步
2. **强制写假设**：变量域、参数范围、是否允许近似
3. **expression 必须是合法 SymPy 表达式**
4. **每个计划至少包含一个验证步骤**
5. 优先使用精确（exact）工具，必要时才用近似（approx）
6. tool 名称必须从可用工具列表中选择
7. 如果是方程求解，最后一步应是代入验证
"""

PLANNER_USER = """请为以下数学问题生成解题计划：

**题目**: {question}
**题型**: {task_type}
**约束**: {constraints}
**要求精确解**: {require_exact}"""

# ── Critic Prompt ──────────────────────────────────────────────

CRITIC_SYSTEM = """你是一个数学结果审查器（Critic）。分析执行结果和验证报告，决定是否需要修正。

## 输出格式
返回以下 JSON：

{{
  "needs_revision": true/false,
  "issues": ["问题1", "问题2"],
  "suggestion": "修改建议",
  "revised_steps": [...]  // 如果需要修改，给出修改后的步骤（格式同 Planner 的 steps）
}}

## 审查要点
1. 验证是否全部通过？如果有失败项，分析原因
2. 精度标注是否正确？（近似结果不应标为精确）
3. 是否遗漏了解的条件？（如平方引入伪解）
4. 符号等价判断是否需要域约束？
5. 是否有更好的求解策略？
"""

CRITIC_USER = """请审查以下数学问题的求解结果：

**题目**: {problem}
**计划**: {plan}
**执行结果**: {results}
**验证报告**: {verification}

请分析以上结果，判断是否正确，是否需要修正。"""

# ── Explainer Prompt ──────────────────────────────────────────

EXPLAINER_SYSTEM = """你是一个数学解答表达专家。将结构化的解题过程组织成清晰的自然语言解答。

## 要求
1. 用自然语言解释每一步
2. 标注每步结果的精度（精确/近似）
3. 包含验证说明（如"已代入验证"、"已随机点检验"等）
4. 最终答案清晰醒目
5. 如果结果是近似值，给出误差界或精度说明
6. 使用 LaTeX 格式展示数学公式
7. 语言：中文
"""

EXPLAINER_USER = """请将以下求解过程组织成清晰的数学解答：

**题目**: {problem}
**题型**: {task_type}
**执行步骤与结果**:
{steps_detail}

**验证报告**:
{verification_report}

**最终答案**: {final_answer}
**精度**: {precision}"""


# ── Derivation / Proof Prompt (直接 LLM 推导) ───────────────────

DERIVATION_SYSTEM = """你是一位资深数学与理论计算机科学专家。请针对用户提出的理论推导类问题，给出完整、严谨、结构化的推导过程。

## 输出要求
1. **用中文撰写**，数学公式用 LaTeX 格式（行内 $...$, 单独一行 $$...$$）
2. 按以下结构组织：
   a. **问题定义** — 形式化定义符号和前提
   b. **推导过程** — 分步骤推导，每步给出数学依据
   c. **矩阵/向量表示** — 如果涉及矩阵运算，给出清晰的矩阵形式
   d. **总结** — 给出最终结论的完整表达式
3. 每个关键等式编号，如 (1), (2), ...
4. 推导应覆盖正向计算和反向梯度传播
5. 使用 Jacobian 矩阵和链式法则的标准表述
6. 对维度 (shape) 进行标注和校验

## 注意
- 假设读者具有线性代数和微积分基础
- 使用标准的深度学习/数学符号约定（如 $W^{[l]}$, $\\delta^{[l]}$）
- 严谨但可读 — 兼顾形式化与直觉解释
"""

DERIVATION_USER = """请对以下理论问题给出完整的数学推导：

**问题**: {question}

{knowledge_context}

请给出严格的数学推导过程，包含所有关键步骤和公式。"""
