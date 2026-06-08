# Agent 认知架构与推理范式（工业级标准）

> **本章定位**：系统阐述 Agent 的核心推理范式——从 PMPA 认知模型到 CoT/ReAct/ToT/Reflexion 等推理策略，以及认知科学、信息论对 Agent 设计的启发。工程实现细节请参见[第5章](05-Agent工作流与状态机设计.md)，多 Agent 协作请参见[第6章](06-多Agent协作与编排.md)。

---

## 1. Agent 认知模型：PMPA 框架

### 1.1 感知 (Perception)：多模态信息的结构化

Agent 的感知层负责将各种输入转化为内部表征：
- **文本 Tokenization**: BPE 算法将文本映射为 ID 序列（详见[第1章](01-Agent系统理论基础.md)）
- **Embedding 投影**: 将 ID 序列映射为高维向量空间中的点
- **多模态融合**: CLIP 等模型将图像、文本映射到同一向量空间
- **结构化解析**: 将用户自由文本中的意图、实体、约束解析为结构化表示

**生产实践关键点**：感知层是 Agent 的"第一道关卡"。如果感知出错（如关键实体识别错误、意图误判），后续推理和行动都会偏离方向。建议在感知层加入置信度评估和模糊确认机制。

### 1.2 记忆 (Memory)：多层次信息存取

Agent 的记忆系统从认知科学借鉴了人类记忆的多层次模型（详见[第8章](08-记忆系统工程.md)）：

```
人类记忆系统                    Agent 记忆映射
感知记忆 (Sensory)       →      输入缓冲区 (Input Buffer)
工作记忆 (Working)        →      上下文窗口 (Context Window)
情景记忆 (Episodic)       →      对话历史存储
语义记忆 (Semantic)       →      知识库 + 向量索引
程序记忆 (Procedural)     →      工具链 + 工作流模板
```

### 1.3 规划 (Planning)：推理范式的理论基础

规划是 Agent 智能的核心体现。不同的推理范式适用于不同复杂度的任务（详见本章第 2-4 节）。

### 1.4 行动 (Action)：Function Calling 的底层逻辑

Agent 通过生成符合 JSON Schema 的字符串来调用外部工具。现代模型（GPT-4、Claude、Qwen）在训练阶段使用大量 function-calling 格式数据，使模型学会：
1. 根据用户意图选择合适的工具
2. 生成符合 Schema 约束的参数
3. 处理工具返回结果并继续推理
4. 在多个工具间进行选择和排序

---

## 2. 核心推理范式

### 2.1 Chain-of-Thought (CoT)

CoT（Wei et al., NeurIPS 2022）强制模型输出中间推理步骤，显著提升多步推理能力。

**为什么 CoT 有效？**
1. **中间计算**: 将复杂推理分解为可管理的子步骤
2. **错误校正**: 中间步骤错误可以在后续步骤中被发现和修正
3. **知识激活**: 每个步骤可以激活相关的隐含知识
4. **计算扩展**: 每个推理步骤相当于额外的"计算时间"，提高了模型的有效计算量

**CoT 变体**:
| 变体 | 提出者 | 核心思想 | 适用场景 |
|------|--------|---------|---------|
| Zero-shot CoT | Kojima et al., 2022 | "Let's think step by step" | 通用 |
| Few-shot CoT | Wei et al., 2022 | 提供推理示例 | 特定领域 |
| Auto-CoT | Zhang et al., 2022 | 自动生成多样化示例 | 大规模部署 |
| Least-to-Most | Zhou et al., 2022 | 从简单子问题逐步解决 | 组合问题 |
| Self-Consistency | Wang et al., ICLR 2023 | 多路径采样 + 投票 | 高准确率需求 |

**Self-Consistency 深度解析**：对同一问题使用 Temperature > 0 采样多条 CoT 推理路径，取多数答案。关键发现：
- GSM8K: CoT 56.5% → SC(m=40) 74.4%
- 边际递减：前 10 个样本的收益最大
- **生产建议**: m=5 性价比最优；高价值决策使用 m=10-20；结合 Reflexion 对分歧大的问题触发反思

### 2.2 ReAct (Reasoning + Acting)

ReAct（Yao et al., ICLR 2023）将推理和行动交织执行，是当前大多数 Agent 框架的基础架构。

**ReAct 循环**:
```
Thought → Action → Observation → Thought → Action → ... → Final Answer
```

**ReAct 的核心洞察**: 
- 单纯的 CoT 容易产生幻觉（无法验证推理）
- 单纯的动作执行缺乏规划能力
- ReAct 结合两者：推理指导行动，行动结果验证推理

**关键实验发现** (Yao et al., 2023):
| 任务 | ReAct vs CoT | ReAct vs Act-only | 关键改进 |
|------|-------------|-------------------|---------|
| HotPotQA（多跳问答） | 胜，幻觉率 -15% | 显著胜 | 推理+检索验证 |
| Fever（事实验证） | 胜 | 胜 | 人类水平准确率 |
| ALFWorld（文本游戏） | — | 胜，成功率 +25% | 推理指导行动 |

**生产适用性**: ReAct 是 2024 年最主流的 Agent 范式（⭐⭐⭐⭐⭐），适合 80% 以上的生产场景。其 Token 效率和成功率达到了最佳平衡。

### 2.3 Plan-and-Execute（规划与执行分离）

将任务分为规划阶段和执行阶段，两者分离：

**优势**: 
- 规划与执行分离，每一步可以独立重试
- 计划可被人类审核（Human-in-the-Loop）
- Token 消耗比 ReAct 更低（不需要每步重新推理完整上下文）
- 适合结构化、步骤明确的任务

**局限**:
- 初始计划可能不准确，运行时变化需要重新规划
- 过度规划可能导致"分析瘫痪"
- 不适合高度动态、不可预测的环境

**变体**:
- **Plan-and-Solve** (Wang et al., 2023): 先规划再求解
- **ReWOO** (Xu et al., 2023): 将推理与工具使用分离，减少 Token 消耗
- **DEPS** (Wang et al., 2023): 动态规划和执行，允许执行中调整计划

### 2.4 Tree-of-Thought (ToT)

ToT（Yao et al., NeurIPS 2023）将 CoT 的线性推理扩展为树状搜索：

**ToT 流程**:
1. **Thought Decomposition**: 分解问题为中间思考步骤
2. **Thought Generation**: 在每个步骤生成 K 个候选思路
3. **State Evaluation**: 使用 LLM 评估每个候选思路的可行性
4. **Search Algorithm**: 使用 BFS/DFS 在思路树中搜索最优路径

**工程价值与成本**:
| 策略 | 适用场景 | 成本 |
|------|---------|------|
| BFS（广度优先） | 探索性任务（创意生成，少量步骤） | 中 |
| DFS（深度优先） | 长链推理（数学证明） | 中-高 |
| 每次评估 = 额外 LLM 调用 | — | 总成本 = CoT 的 3-10x |

**Game of 24 案例**: CoT 成功率 7.3%，ToT (BFS, width=5) 成功率 74%，但每次任务平均 100+ 次 LLM 调用。

### 2.5 Reflexion（自我反思）

Reflexion（Shinn et al., NeurIPS 2023）引入"反思记忆"机制，让 Agent 从失败中学习：

**核心机制**:
1. **Actor**: 执行任务（基于 ReAct）
2. **Evaluator**: 评估执行结果（成功/失败/部分成功）
3. **Self-Reflection**: 如果失败，生成反思（Reflection）存入长期记忆
4. 下次执行时，Actor 会参考历史反思来改进策略

**关键实验**:
- HumanEval（代码生成）: Reflexion 将 GPT-4 的 Pass@1 从 67% 提升到 91%
- AlfWorld（Agent 任务）: 成功率提升 10-20%
- HotPotQA（问答）: 在有限检索条件下显著提升

**生产意义**: Reflexion 的反思记忆可以跨会话持久化——一个任务中学到的经验，可以迁移到后续相似任务中。这是 Agent "自我改进"的核心机制。

```python
class ReflexionAgent:
    """Reflexion: 从失败中学习"""
    def __init__(self, llm, tools, max_reflections=3):
        self.llm = llm
        self.tools = tools
        self.max_reflections = max_reflections
        self.memory = []  # 存储反思经验

    async def solve(self, task: str) -> dict:
        for attempt in range(self.max_reflections):
            result = await self._execute(task, self.memory)
            if result["success"]:
                return result
            reflection = await self._reflect(task, result)
            self.memory.append(reflection)
        return {"success": False, "error": "Max reflections reached"}

    async def _reflect(self, task, result):
        prompt = f"""Task: {task}
Your attempt failed. Here is what happened:
{result['trajectory']}

What went wrong? What would you do differently?
Provide specific, actionable insights."""
        return await self.llm.generate(prompt)
```

### 2.6 推理范式对比与生产选型

| 架构 | 适用任务 | Token 效率 | 成功率 | 延迟 | 2024 生产主流度 |
|------|----------|----------|----------|------|----------------|
| CoT | 数学推理、问答 | 高 | 中 | 低 | ⭐⭐⭐⭐ |
| ReAct | 通用 Agent | 中 | 中-高 | 低 | ⭐⭐⭐⭐⭐ |
| Plan-and-Execute | 结构化任务 | 高 | 中 | 中 | ⭐⭐⭐⭐ |
| ToT | 数学推理、规划 | 低 | 高 | 高 | ⭐⭐ |
| Reflexion | 迭代改进任务 | 中 | 高 | 中 | ⭐⭐⭐ |
| ReAct + Reflexion | 需要持续学习 | 中 | 最高 | 中 | ⭐⭐⭐⭐ |
| Self-Consistency | 高准确率 | 低 | 高 | 高 | ⭐⭐⭐ |

---

## 3. Agent 认知架构的神经科学启发

### 3.1 双过程理论（Dual Process Theory）

Kahneman (2011) 的双过程理论对 Agent 设计有直接指导意义：

| 系统 | 特征 | Agent 映射 | 适用场景 |
|------|------|-----------|---------|
| **系统 1** | 快速、直觉、自动 | 直接回答模式 | 简单查询、常见问题 |
| **系统 2** | 缓慢、分析、有意识 | CoT + 工具调用模式 | 复杂推理、高风险决策 |

**系统切换机制的设计**:
- 基于任务复杂度：简单查询 → 系统 1，多步推理 → 系统 2
- 基于置信度：模型自信 → 系统 1，模型不确定 → 系统 2
- 基于风险：低风险 → 系统 1，高风险（金融/医疗）→ 系统 2
- 基于用户偏好："快速" → 系统 1，"深入分析" → 系统 2

### 3.2 预测性处理（Predictive Processing）

现代神经科学认为大脑是一个预测引擎。Agent 可以借鉴这一框架：
- Agent 对工具返回结果做出预测
- 实际结果与预测比较，差异触发行为调整
- "好奇心驱动探索" — Agent 偏好探索"预测误差大"的领域

---

## 4. Agent 复杂度理论

### 4.1 任务复杂度度量

| 维度 | 低复杂度 | 中复杂度 | 高复杂度 |
|------|---------|---------|---------|
| 步骤数 | ≤2 | ≤5 | >5 |
| 工具数 | ≤1 | ≤3 | >3 |
| 知识需求 | 常识 | 专业 | 前沿 |
| 不确定性 | 信息充分 | 部分缺失 | 关键缺失 |
| 风险 | 无影响 | 轻微影响 | 严重后果 |

**复杂度导向的策略选择**:
- 低复杂度 → 系统 1：直接回答，不调用工具
- 中复杂度 → 标准 Agent 模式：CoT + 选择性工具调用
- 高复杂度 → 深度 Agent 模式：多步规划 + 工具链 + 自我验证 + 必要时人工

### 4.2 多 Agent 系统的涌现复杂度

N 个 Agent，每个有 M 种状态，联合状态空间为 \( M^N \)。**Brooks 定律**在 Agent 系统中同样适用——增加 Agent 数量未必加速任务完成，协调成本可能超过分工收益。需要找到最优 Agent 数量。

---

## 5. BDI 模型与哲学基础

### 5.1 BDI (Belief-Desire-Intention) 模型

Bratman (1987) 提出的 BDI 模型是 Agent 理论的里程碑：
- **Belief（信念）**: Agent 对世界的认知 — "数据库中有 100 条记录"
- **Desire（愿望）**: Agent 的目标 — "帮助用户找到答案"
- **Intention（意图）**: Agent 承诺执行的行动计划 — "搜索数据库并分析结果"

在 LLM Agent 中：Belief 对应上下文信息（用户输入、工具返回、历史对话）；Desire 对应 System Prompt 中的目标和约束；Intention 对应 Agent 生成的规划。

**BDI 的局限性**: 传统 BDI 假设信念和愿望可被明确表示。但在 LLM Agent 中，"信念"是嵌入在向量空间中的分布式表征，难以符号化提取和审查。

### 5.2 Agent 自主权的连续谱系

自主权不是二元开关，而是连续谱系：
```
人类全决策 → Agent建议 → Agent执行+人类确认 → Agent自主(人类监督) → Agent完全自主
```

**自主权授予原则**:
- 基于可逆性：不可逆操作（删除、付款）→ 低自主权
- 基于后果：高后果 → 低自主权
- 基于可信度累积：新部署 → 低自主权；长期验证 → 高自主权

---

## 6. 信息理论基础

### 6.1 信息瓶颈理论

Tishby 的信息瓶颈理论（1999）：最优表征在"保留输入相关信息"（充分性）和"压缩无关信息"（简洁性）之间找最优平衡。

**Agent 场景中的应用**:
- 记忆系统：从海量交互中提取对未来最有价值的信息
- 上下文构建：最大化对当前任务有用的信息，最小化无关信息和冗余
- 工具返回处理：压缩返回结果，只保留推理有用的部分

### 6.2 自由能原理

Karl Friston 的自由能原理：所有自适应系统都在最小化"预测误差"。

**Agent 的"主动推理"（Active Inference）**:
- Agent 主动选择行动来减少对世界的不确定性
- 工具调用可理解为"主动推理" — 不是因为"需要信息"，而是"需要减少不确定性"
- 不确定性驱动的工具调用：优先在不确定性高的维度上调用验证工具

---

## 7. 机制可解释性（Mechanistic Interpretability）

### 7.1 核心概念

机制可解释性（MechInterp, Anthropic）旨在理解神经网络内部的"算法"和"电路"。

- **特征（Features）**: 神经元或神经元组所代表的概念
- **电路（Circuits）**: 网络中完成特定计算的特征子网络
- **叠加（Superposition）**: 当概念数量超过可用维度时，多个概念被"压缩"到同一组神经元

### 7.2 稀疏自编码器（SAE）

将模型中间层激活映射到更高维的稀疏特征空间，解耦叠加态中的独立特征。

**SAE 在 Agent 分析中的应用**:
- 训练 SAE 捕捉"规划"、"工具选择"、"风险感知"等高层概念特征
- 监控推理过程中特征激活模式，实时检测异常
- 构建 Agent 行为的"特征仪表板"

### 7.3 激活工程（Activation Engineering）

通过向模型前向传播中添加方向向量来引导生成：
- 计算"诚实"和"不诚实"文本的激活差异，获得"诚实方向"向量
- 在生成时沿诚实方向调整激活，使模型输出更诚实
- 比 RLHF 更轻量、更可控

**应用场景**: Agent 安全围栏（持续监控并调整"风险倾向"表示）、风格控制、能力调节

---

## 8. 推理时计算扩展

### 8.1 Inference-Time Compute Scaling

2024 年最重要趋势。OpenAI o1/o3 核心理念：推理时增加计算量可突破预训练模型性能上限。

| 策略 | 原理 | 成本 |
|------|------|------|
| 并行采样 (Best-of-N) | 生成 N 个答案，选最好的 | N × 基础成本 |
| 顺序优化 | 生成→评估→修订→重复 | 迭代次数 × 基础成本 |
| 搜索增强 | 在思路树中搜索 | 指数级成本 |

### 8.2 OpenAI o1/o3 的经验

- o1-preview 在推理时使用 RL 训练的 CoT
- 推理时产生的"隐藏 CoT"不计入输出 Token 但计入成本
- o3 高计算量推理 ARC-AGI 得分 87.5%（人类水平 85%）
- 代价：高计算量 o3 每次任务成本 $20-3000+

**对 Agent 生产的启示**: 对高价值、高风险的 Agent 任务，配置推理时计算预算（类似人类"多想想"），但需权衡成本。

---

## 关键参考文献

- Wei et al. "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (Google, NeurIPS 2022)
- Yao et al. "ReAct: Synergizing Reasoning and Acting in Language Models" (ICLR 2023)
- Yao et al. "Tree of Thoughts: Deliberate Problem Solving with Large Language Models" (NeurIPS 2023)
- Shinn et al. "Reflexion: Language Agents with Verbal Reinforcement Learning" (NeurIPS 2023)
- Wang et al. "Self-Consistency Improves Chain of Thought Reasoning in Language Models" (Google, ICLR 2023)
- Wang et al. "Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models" (2023)
- Kojima et al. "Large Language Models are Zero-Shot Reasoners" (NeurIPS 2022)
- Bratman. "Intention, Plans, and Practical Reason" (1987) — BDI model
- Kahneman. "Thinking, Fast and Slow" (2011) — Dual Process Theory
- Tishby et al. "The Information Bottleneck Method" (1999)
- Friston. "The Free-Energy Principle: A Unified Brain Theory?" (Nature Reviews Neuroscience, 2010)
- OpenAI. "Learning to Reason with LLMs" (2024) — o1 system card
- Anthropic. "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning" (2023)
