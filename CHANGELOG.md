# 版本变更记录 (Changelog)

本文件记录 Math Knowledge Agent 的所有重要版本变更。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

---

## [0.1.0] - 2026-02-16

### 新增

#### 核心架构
- **多智能体协作框架**: Router → Planner → Executor → Verifier → Critic 全流程编排
- **结构化中间表示 (IR)**: 20 种工具枚举，支持步骤依赖和精度标注
- **9 种数学题型分类**: 计算、方程求解、证明、组合、概率、微积分、线性代数、数论、通用
- **自动回溯重试**: Critic 审查失败时自动 replan + 重执行（最多 3 次）

#### 工具层 (20 个工具)
- **CAS 工具 (14 个)**: SymPy 符号计算 — 化简、求解、积分、求导、极限、级数、因式分解、展开、矩阵、求和、求积、组合、概率、自定义
- **数值工具 (4 个)**: mpmath/NumPy 高精度 — 求值、求根、数值积分、蒙特卡洛
- **形式化验证 (2 个)**: Lean 4 + Mathlib — 形式化验证、类型检查
- **sympy_custom 增强**: 支持多行代码执行 (exec+eval)、安全内置函数、import 别名处理

#### 验证层 (5 种策略)
- **代入校验**: 解代回原方程检验，权重 1.5
- **符号等价**: simplify(lhs - rhs) == 0，权重 1.5
- **随机点检验**: 采样 20 点数值比较，权重 1.0
- **边界检查**: 概率 ∈ [0,1]、方差 ≥ 0，权重 0.8
- **数值交叉验证**: SymPy vs mpmath 高精度比对，权重 1.3

#### 知识层
- **知识库 (KnowledgeStore)**: JSON 持久化、SHA256 语义指纹去重、多维检索
- **经验管理 (ExperienceManager)**: 策略成功率学习、失败模式记录、策略推荐
- **RAG 检索器**: 多源检索 + 充分性评估 + 上下文构建

#### Web 搜索回退
- **DuckDuckGo / Google**: 本地知识不足时自动搜索互联网
- **本地缓存**: 7 天 TTL，避免重复搜索
- **数学过滤**: 优先保留含公式的页面

#### LLM 集成
- **OpenAI API 兼容**: 支持 GPT-4o 等云端模型
- **Ollama 本地模型**: 通过 OpenAI 兼容 API 对接 Qwen2.5 等
- **纯规则模式**: 无需 LLM，6 种内置规则策略
- **LLM 直接推导模式**: 针对 PROOF 类型问题（反向传播、理论证明等）

#### 导出层
- **HTML 导出**: MathJax 公式渲染、浅色/深色主题、打印样式
- **LaTeX 导出**: ctex 中文支持、amsmath/amssymb 排版、tcolorbox 信息框
- **PDF 导出**: 自动检测 XeLaTeX/pdfLaTeX、支持 MacTeX/TeX Live/MiKTeX
- **中间文件清理**: 编译后自动清理 20 种 TeX 中间文件

#### CLI 与用户界面
- **Rich 终端输出**: Panel、Markdown、彩色状态显示
- **交互模式**: REPL 循环，支持 :html/:pdf/:latex/:off/:quit 命令
- **导出参数**: --export-html / --export-latex / --export-pdf

#### 测试
- **112 项测试**: 工具 (18) + 验证器 (15) + 编排器 (10) + 知识库 (16) + RAG+Lean (13) + 导出 (44)
- **全部通过**: pytest tests/ -v

#### 示例
- **demo.py**: 8 个功能演示（纯 CAS 模式）
- **backprop_matrix.py**: 反向传播矩阵推导（10 步 CAS 符号计算）

---

## [未来计划]

- [ ] 支持更多 LLM 后端（Claude、DeepSeek API 等）
- [ ] Web UI 界面
- [ ] 多语言提示词支持（英文/日文）
- [ ] 图形化数学表达式输入
- [ ] 分布式工具执行
- [ ] 更多 SymPy 工具（微分方程、张量计算等）
