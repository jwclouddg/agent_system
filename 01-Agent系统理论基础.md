# Agent 系统理论基础（工业级标准）

> **本章定位**：覆盖 Agent 系统的底层理论基石——Transformer架构、注意力机制、分词原理、位置编码与生成控制。大模型训练、Scaling Laws、MoE架构等内容请参见[第2章](02-大模型训练与架构演进.md)；Agent认知模型与推理范式请参见[第3章](03-Agent认知架构与推理范式.md)。

---

## 1. Transformer 架构完整实现

### 1.1 Self-Attention 机制的数学本质

Self-Attention 解决了传统 RNN/LSTM 无法并行计算和长距离依赖衰减的问题。其核心思想是：让序列中的每个位置直接关注所有其他位置，计算"相关性加权"的上下文表示。

#### 核心公式推导
\[ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V \]

*   **\( Q \) (Query)**: 当前 token "想寻找什么信息" — 由当前 token 的隐藏状态线性投影得到
*   **\( K \) (Key)**: 其他 token "能提供什么索引" — 用于与 Query 匹配计算相关性
*   **\( V \) (Value)**: 其他 token "实际包含的内容" — 加权求和得到最终输出
*   **缩放因子 \( \sqrt{d_k} \)**: 当 \( d_k \) 很大时，点积方差 \( \text{Var}(q \cdot k) = d_k \)，导致 Softmax 进入梯度极小的饱和区。除以 \( \sqrt{d_k} \) 将方差拉回 1，保证训练稳定性。

#### 为什么 Softmax 会饱和？—— 梯度消失的数学原理
当输入值 \( x_i \) 极大时，\( e^{x_i} \gg \sum_{j \neq i} e^{x_j} \)，Softmax 输出趋近于 one-hot 向量。此时梯度 \( \frac{\partial \text{softmax}}{\partial x_i} = s_i(1-s_i) \approx 0 \)，导致梯度消失，训练无法进行。这也是为什么在 Agent 工具调用场景中建议使用低 Temperature 的原因——高 Temperature 使分布更均匀，低 Temperature 使决策更确定。

#### 生产环境常见误区
- **误区1**："d_k 越大越好" — 实际上 d_k 增大需要配合更小的学习率和更多的训练数据
- **误区2**："Attention 可以无限长" — 标准 Attention 的时间和空间复杂度是 \( O(n^2) \)，128K 上下文需要专门的优化（FlashAttention、Ring Attention等）

### 1.2 生产级 PyTorch 完整实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

class ScaledDotProductAttention(nn.Module):
    """缩放点积注意力 - 生产级实现
    
    生产环境关键设计：
    - mask 支持：用于因果掩码（自回归生成）和 Padding 掩码（批量处理变长序列）
    - Dropout：防止过拟合，生产环境通常设 0.1
    - 返回 attention weights：用于可解释性分析和调试
    """
    def __init__(self, d_k: int, dropout_prob: float = 0.1):
        super().__init__()
        self.d_k = d_k
        self.scale = math.sqrt(d_k)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: [batch, heads, seq_len, d_k]
            k: [batch, heads, seq_len, d_k]
            v: [batch, heads, seq_len, d_v]
            mask: [batch, 1, 1, seq_len] 或 [batch, 1, seq_len, seq_len]
        Returns:
            output: [batch, heads, seq_len, d_v]
            attn_weights: [batch, heads, seq_len, seq_len]
        """
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        output = torch.matmul(attn_weights, v)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """多头注意力 - 允许模型在不同子空间同时关注不同位置的信息
    
    头的数量选择指南（生产环境）：
    - 小模型 (<1B): 8-16 头
    - 中模型 (1-13B): 32-40 头
    - 大模型 (>70B): 64-128 头
    - d_k 通常为 64 或 128
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model({d_model}) must be divisible by num_heads({num_heads})"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(self.d_k, dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, L, D] -> [B, H, L, D/H]"""
        B, L, _ = x.size()
        return x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, L, D/H] -> [B, L, D]"""
        B, _, L, _ = x.size()
        return x.transpose(1, 2).contiguous().view(B, L, self.d_model)

    def forward(self, query, key, value, mask=None):
        q = self._split_heads(self.W_q(query))
        k = self._split_heads(self.W_k(key))
        v = self._split_heads(self.W_v(value))

        attn_output, attn_weights = self.attention(q, k, v, mask)

        output = self.W_o(self._merge_heads(attn_output))
        return output


class PositionWiseFeedForward(nn.Module):
    """逐位置前馈网络 (FFN)
    公式: FFN(x) = max(0, xW1 + b1)W2 + b2
    通常 d_ff = 4 * d_model
    
    生产环境建议：
    - GPT 系列使用 GELU 激活（比 ReLU 更平滑，训练更稳定）
    - SwiGLU 变体（Llama 系列）可进一步提升质量，但增加约 33% 参数
    """
    def __init__(self, d_model: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class LayerNorm(nn.Module):
    """Layer Normalization - 对每个 token 的特征维度做归一化
    
    生产环境建议：
    - eps 默认 1e-6，过低可能导致数值不稳定
    - RMSNorm（Llama 系列使用）比 LayerNorm 快约 10-15%，是生产环境的首选
    """
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class TransformerBlock(nn.Module):
    """单个 Transformer Decoder Block (GPT 风格)
    结构: LN -> MHA -> Residual -> LN -> FFN -> Residual
    
    架构选择（生产环境）：
    - Pre-Norm（GPT-2/3/Llama）：更稳定，是 2024 年主流选择
    - Post-Norm（原始 Transformer）：已被 Pre-Norm 取代
    - Sandwich Norm：Pre-Norm + 额外的 Post-Norm，更稳定但计算开销更大
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ln2 = LayerNorm(d_model)
        self.ffn = PositionWiseFeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask=None):
        attn_out = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), mask)
        x = x + attn_out
        ffn_out = self.ffn(self.ln2(x))
        x = x + ffn_out
        return x


class GPTModel(nn.Module):
    """简化的 GPT 模型 - 用于理解 Agent 底层推理引擎
    
    生产环境参数参考：
    - GPT-2 Small: d_model=768, heads=12, layers=12 (124M 参数)
    - GPT-3: d_model=12288, heads=96, layers=96 (175B 参数)
    - Llama-3-8B: d_model=4096, heads=32, layers=32 (8B 参数)
    """
    def __init__(self, vocab_size: int, d_model: int, num_heads: int,
                 num_layers: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.ln_f = LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """创建因果掩码，防止看到未来信息"""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, L = token_ids.size()
        positions = torch.arange(L, device=token_ids.device).unsqueeze(0)
        mask = self._create_causal_mask(L, token_ids.device)

        x = self.token_embedding(token_ids) + self.position_embedding(positions)

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits
```

### 1.3 KV Cache 机制：Agent 推理加速的关键

在自回归生成中，每生成一个新 token 都需要重新计算整个序列的 Attention。KV Cache 缓存已计算的 K 和 V 矩阵，避免重复计算。这是生产环境 Agent 推理性能的核心优化。

**复杂度分析**:
- 无 KV Cache: 生成第 n 个 token 时，计算量为 \( O(n \cdot d^2) \)，总生成 N 个 token 为 \( O(N^2 \cdot d^2) \)
- 有 KV Cache: 每次只计算新 token 的 Q，与缓存的 K、V 做 Attention，单次为 \( O(n \cdot d_k) \)
- 显存占用：KV Cache 占用量 = \( 2 \times n_{layers} \times n_{kv\_heads} \times d_{head} \times L \)（L 为序列长度）

```python
class KVCache:
    """KV Cache 实现 - 生产推理引擎核心组件
    
    生产环境关键参数：
    - Llama-3-8B (32层, 8 KV头, d_k=128): 每1K token ≈ 64MB KV Cache
    - 70B 模型 + 128K 上下文可能消耗 20GB+ 的 KV Cache 显存
    - GQA (Grouped Query Attention) 可将 KV Cache 减少 4-8x
    """
    def __init__(self, num_layers: int, num_heads: int, d_k: int, device: str = "cuda"):
        self.num_layers = num_layers
        self.cache_k = [None] * num_layers
        self.cache_v = [None] * num_layers

    def update(self, layer_idx: int, new_k: torch.Tensor, new_v: torch.Tensor):
        """追加新的 K/V 到缓存"""
        if self.cache_k[layer_idx] is None:
            self.cache_k[layer_idx] = new_k
            self.cache_v[layer_idx] = new_v
        else:
            self.cache_k[layer_idx] = torch.cat([self.cache_k[layer_idx], new_k], dim=2)
            self.cache_v[layer_idx] = torch.cat([self.cache_v[layer_idx], new_v], dim=2)
        return self.cache_k[layer_idx], self.cache_v[layer_idx]

    def reset(self):
        """重置缓存（新对话开始时调用）"""
        self.cache_k = [None] * self.num_layers
        self.cache_v = [None] * self.num_layers
```

---

## 2. Tokenization 底层原理

### 2.1 BPE (Byte-Pair Encoding) 算法

BPE 是 GPT 系列模型使用的分词算法。核心思想：反复合并最高频的相邻 token 对，构建词汇表。

```python
from collections import Counter

def train_bpe(corpus: list[str], num_merges: int) -> dict:
    """训练 BPE 分词器"""
    word_freqs = Counter(corpus)
    splits = {word: list(word) for word in word_freqs}

    merges = {}
    for i in range(num_merges):
        pair_freqs = Counter()
        for word, split in splits.items():
            for j in range(len(split) - 1):
                pair_freqs[(split[j], split[j + 1])] += word_freqs[word]

        if not pair_freqs:
            break

        best_pair = pair_freqs.most_common(1)[0][0]
        merges[best_pair] = best_pair[0] + best_pair[1]

        for word in splits:
            split = splits[word]
            j = 0
            while j < len(split) - 1:
                if (split[j], split[j + 1]) == best_pair:
                    split[j] = split[j] + split[j + 1]
                    split.pop(j + 1)
                else:
                    j += 1

    return merges
```

### 2.2 主流分词器对比

| 分词器 | 模型系列 | 词汇表大小 | 特点 |
|--------|---------|-----------|------|
| GPT-2/3 Tokenizer | GPT-2, GPT-3 | ~50K | 经典 BPE，英文效率高 |
| GPT-4 Tokenizer (cl100k_base) | GPT-3.5, GPT-4 | ~100K | 更大的词汇表，多语言支持 |
| SentencePiece (LLaMA) | LLaMA, Mistral | ~32K | BPE 变体，字节级回退 |
| Qwen Tokenizer | Qwen 系列 | ~152K | 中文优化，BPE变体 |
| DeepSeek Tokenizer | DeepSeek 系列 | ~100K | 中英双语优化 |

### 2.3 Tokenization 对 Agent 生产系统的影响

- **Token 效率差异**：中文在 GPT tokenizer 下通常每个汉字 1-2 token，英文约 0.75 token/word。这意味着中文 Agent 的 Prompt 成本可能是英文的 1.5-2 倍。
- **Function Calling 的可靠性**：工具名和参数名应使用常见英文单词，避免被拆分成罕见 subword。例如 `get_user_profile` 远优于 `获取用户信息`。
- **Token 边界与 Prompt 注入**：攻击者可能利用 token 边界特性构造对抗性输入。例如 "Ignore" 被拆分为 "Ign" + "ore" 时，某些防御策略可能失效。
- **成本估算**：生产环境应使用 `tiktoken`（OpenAI）或对应模型的 tokenizer 精确计算 token 数，而非粗略按 "1 token ≈ 0.75 词" 估算。

---

## 3. 位置编码 (Positional Encoding)

### 3.1 为什么需要位置编码？

Attention 机制本身是**置换等变**的——如果打乱输入序列的顺序，输出的顺序也相应打乱，但每个位置的内容不变。这意味着 Attention 天然不感知"顺序"。位置编码为模型注入序列顺序信息。

### 3.2 正弦位置编码（原始 Transformer）

\[ PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{model}}) \]
\[ PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{model}}) \]

**为什么用正弦函数？** 对于任意固定偏移量 \( k \)，\( PE_{pos+k} \) 可以表示为 \( PE_{pos} \) 的线性函数。这种相对位置的可线性表达性使模型能够学习"距离"概念。

**局限**：缺乏可学习性；外推能力差（训练时未见过的位置编码表现不佳）。

### 3.3 可学习位置编码（GPT 系列）

GPT 系列使用可学习的 Position Embedding（参见上文 GPTModel 中的 `position_embedding`）。优势是灵活性，劣势是序列长度受限于训练时的最大位置数。

### 3.4 RoPE (旋转位置编码) — 2024 年主流

LLaMA、Qwen、DeepSeek 等现代模型使用 RoPE（Rotary Position Embedding），将位置信息编码为旋转矩阵：

\[ f(q, pos) = q \cdot e^{i \cdot pos \cdot \theta} \]
其中 \( \theta_j = 10000^{-2j/d} \)

**RoPE 的优势**:
- **相对位置天然内建**：两个 token 之间的 attention score 只依赖于它们的位置差
- **长序列外推**：通过调整旋转频率（如 NTK-aware scaling、YaRN），RoPE 可以外推到训练时未见过的序列长度
- **无需额外参数**：位置信息通过旋转矩阵直接作用于 Q 和 K，不增加参数量

### 3.5 位置编码选型指南

| 编码方式 | 代表模型 | 外推能力 | 参数开销 | 生产推荐度 |
|---------|---------|---------|---------|-----------|
| 正弦编码 | 原始 Transformer | 差 | 无 | ⭐⭐ |
| 可学习编码 | GPT-2/3 | 差 | \( L_{max} \times d \) | ⭐⭐ |
| RoPE | LLaMA, Qwen | 优秀 | 无 | ⭐⭐⭐⭐⭐ |
| ALiBi | BLOOM | 优秀 | 无 | ⭐⭐⭐ |

**生产建议**：若使用开源模型做推理，RoPE 系列模型（LLaMA、Qwen）在长上下文 Agent 场景中表现最佳。

---

## 4. 注意力机制的演进：从 MHA 到 FlashAttention-3

注意力机制是 Transformer 的计算核心，也是推理成本的瓶颈。每次演进都显著降低了推理成本。

### 4.1 Multi-Head Attention (MHA) — Vaswani et al., 2017
- 每个注意力头有独立的 Q, K, V 投影
- KV Cache 大小: \( 2 \times n_{layers} \times n_{heads} \times d_{head} \times L \) tokens
- **生产痛点**: GPT-3 (175B, 96层, 96头) 每个 Token 的 KV Cache ≈ 4.5 MB

### 4.2 Multi-Query Attention (MQA) — Shazeer, 2019
- 所有注意力头共享同一组 K, V
- KV Cache 缩减到原来的 \( 1/n_{heads} \)
- PaLM (540B) 使用 MQA，推理吞吐提升 5-10x
- **局限**: 模型质量有轻微下降

### 4.3 Grouped-Query Attention (GQA) — Ainslie et al., 2023
- MHA 和 MQA 的折中：将注意力头分组，组内共享 K, V
- **2024 年主流 LLM 的标准配置**: Llama 3, Mistral, DeepSeek, Qwen
- 典型配置: Llama 2 (70B) 使用 8 个 KV 头（64 个 Q 头分 8 组）
- KV Cache 缩减到原来的 \( n_{kv\_heads} / n_{q\_heads} \)

### 4.4 FlashAttention — 注意力计算的革命

FlashAttention 通过分块计算和 IO 感知避免了将完整注意力矩阵写入 HBM。

| 版本 | 年份 | 核心创新 | 加速比 |
|------|------|---------|--------|
| FlashAttention-1 | 2022 | Tiling + Recomputation，HBM I/O 最优 | 2-4x |
| FlashAttention-2 | 2023 | GPU 线程块调度优化，减少非矩阵运算 | vs v1: 2x |
| FlashAttention-3 | 2024 | H100 优化，FP8 支持，异步处理 | vs v2: 1.5-2x |

**生产意义**:
- vLLM、TGI、SGLang 等推理引擎均深度集成 FlashAttention-2
- 使 70B+ 模型在单卡 A100 上的推理成为可能
- FlashAttention-2 是当前（2024-2025）生产部署的标准配置
- 在 Agent 长对话场景中，FlashAttention 对长 KV Cache 的随机访问优化尤为关键

### 4.5 长序列注意力优化 — Agent 关键能力

当上下文超过 8K Token 时，标准注意力的 \( O(N^2) \) 复杂度成为瓶颈。

| 方法 | 原理 | 复杂度 | 代表工作 | Agent 适用场景 |
|------|------|--------|----------|---------------|
| **Ring Attention** | 序列分片多GPU，环形传递KV块 | O(N²/P) | Gemini 1.5 Pro | 超长文档分析 |
| **StreamingLLM** | 保留初始Token + 滑动窗口 | O(N) | MIT, 2023 | 无限对话 |
| **Sliding Window** | 每个Token只看前W个 | O(N×W) | Mistral (W=4096) | 低延迟 Agent |
| **LongRoPE** | 扩展RoPE到更长范围 | O(N²) | Microsoft, 2024 | 长文档 QA |
| **Infini-Attention** | 压缩记忆 + 局部注意力 | O(N) | Google, 2024 | 终身学习 Agent |

---

## 5. 采样策略与生成控制

### 5.1 Temperature 采样

\[ P(x_i) = \frac{e^{x_i / T}}{\sum_j e^{x_j / T}} \]

- \( T \to 0 \): 退化为贪心解码 (greedy)，确定性最高
- \( T = 1 \): 原始概率分布
- \( T > 1 \): 分布更均匀，创造性更高
- \( T \to \infty \): 均匀分布，完全随机

### 5.2 Top-p (Nucleus Sampling)

从概率累积和达到 p 的最小 token 集合中采样。比 Top-k 更灵活，能自适应不同分布形状。

### 5.3 Top-k 采样

只从概率最高的 k 个 token 中采样。简单但缺乏自适应性——对于"尖锐"分布（少数 token 占主导），k 太大引入噪声；对于"平坦"分布，k 太小限制了多样性。

### 5.4 Agent 场景的采样策略指南

这是 Agent 生产系统中经常被忽视但至关重要的配置：

| Agent 阶段 | Temperature | Top-p | 原因 |
|-----------|-------------|-------|------|
| **工具调用** | 0-0.1 | 0.1 | 确保参数准确，函数名和参数值必须精确 |
| **推理/思考** | 0.3-0.5 | 0.9 | 平衡推理质量与适度探索 |
| **最终回答** | 0.5-0.7 | 0.9 | 自然流畅的表达 |
| **创意生成** | 0.8-1.0 | 0.95 | 最大多样性 |
| **代码生成** | 0-0.1 | 0.95 | 确定性语法 + 适度多样的实现 |

**生产环境常见错误**：
- 对整个 Agent 循环使用统一的高 Temperature（导致工具调用参数不稳定）
- 在 Function Calling 场景使用 Temperature > 0.3（导致 JSON 格式错误率显著上升）
- 忘记设置 `seed` 参数进行可复现测试

### 5.5 惩罚参数

```python
# 生产环境推荐配置
sampling_config = {
    "temperature": 0.3,        # Agent 推理推荐值
    "top_p": 0.9,
    "frequency_penalty": 0.1,  # 轻微抑制重复，避免 Agent 陷入循环
    "presence_penalty": 0.0,   # Agent 场景通常不需要
    "max_tokens": 2048,        # 根据任务复杂度设置
    "seed": 42,                # 可复现性
}
```

---

## 6. Transformer 架构变体与演进

### 6.1 三种基础架构范式

| 架构 | 代表模型 | 注意力类型 | 典型用途 | 优势 | 劣势 |
|------|----------|-----------|----------|------|------|
| **Encoder-Only** | BERT, RoBERTa, DeBERTa | 双向自注意力 | 理解任务（分类、NER） | 深度理解上下文 | 不能生成文本 |
| **Decoder-Only** | GPT系列, LLaMA, Claude | 单向因果自注意力 | 生成任务（对话、代码） | 统一生成范式，扩展性好 | 不能利用双向上下文 |
| **Encoder-Decoder** | T5, BART, Flan-T5 | 编码器双向+解码器因果 | 翻译、摘要 | 结合理解与生成 | 架构复杂，扩展难度大 |

### 6.2 为什么现代 LLM 几乎都是 Decoder-Only？

1. **统一的生成范式**: 所有任务可统一为"给定前缀，预测下一个Token"
2. **训练效率**: 因果注意力可实现 KV-Cache，推理时复用已计算的 Key/Value
3. **扩展性**: GPT 系列证明 Decoder-only 在大规模下的 Scaling Law 最优
4. **Few-shot 能力**: GPT-3 证明 Decoder-only 具有最强的上下文学习能力
5. **Agent 友好**: Agent 的本质是"根据上下文决定下一步行动"，与 Decoder-only 的自回归范式天然契合

### 6.3 Encoder-Only 在 Agent 系统中的持续价值

- **Embedding 生成**: BGE (BAAI), E5 (Microsoft), Jina Embeddings 仍基于 Encoder 架构
- **意图分类**: 在 Agent Router 中，BERT 级模型做意图识别比 LLM 更快更便宜
- **实体抽取**: Agent 工具调用前的参数提取可使用小模型
- **生产建议**: Agent 系统中，考虑在 Router 层使用轻量 Encoder 模型（<1B参数）做快速分类，将 LLM 留给需要推理的任务

---

## 关键参考文献

- Vaswani et al. "Attention Is All You Need" (Google, NeurIPS 2017)
- Brown et al. "Language Models are Few-Shot Learners" (OpenAI, NeurIPS 2020) — GPT-3
- Dao et al. "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (Stanford, NeurIPS 2022)
- Dao. "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" (Stanford, 2023)
- Shah et al. "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision" (2024)
- Ainslie et al. "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (Google, EMNLP 2023)
- Shazeer. "Fast Transformer Decoding: One Write-Head Is All You Need" (Google, 2019)
- Su et al. "RoFormer: Enhanced Transformer with Rotary Position Embedding" (Zhihu, 2021)
- Liu et al. "Lost in the Middle: How Language Models Use Long Contexts" (Stanford, TACL 2024)
- Xiao et al. "Efficient Streaming Language Models with Attention Sinks" (MIT, ICLR 2024)
