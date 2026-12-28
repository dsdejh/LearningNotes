# 一、什么是 Transformer？

Transformer 是一种基于**注意力机制**（Attention）的深度学习神经网络架构，由 Google 的研究团队在 2017 年发表的论文《Attention Is All You Need》中提出。

它是现代大语言模型（LLM）的核心基础架构，例如：

- GPT 系列
- BERT
- DeepSeek
- LLaMA
- 通义千问（Qwen）

除此之外，Transformer 还广泛应用于计算机视觉、语音识别、多模态和时间序列预测等领域。

**Transformer 的核心思想是，让模型在理解一个词的时候，动态关注上下文中与其相关的其他词。**

---

# 二、为什么需要 Transformer？

在 Transformer 出现之前，自然语言处理主要使用 RNN、LSTM、GRU 等循环神经网络。

假设有这样一句话：

> 小明把苹果放进冰箱，因为它需要冷藏。

这里的“它”指的是苹果。

模型需要建立“它”和“苹果”之间的关联，才能正确理解这句话。

传统 RNN 需要按照顺序逐个处理词语，而 Transformer 可以通过注意力机制直接建立词语之间的联系。

| 特性 | RNN | LSTM | Transformer |
|---|---|---|---|
| 核心机制 | 循环结构 | 门控机制 | 注意力机制 |
| 训练并行能力 | 弱 | 弱 | 强 |
| 长距离依赖 | 较弱 | 有一定改善 | 较强 |
| 信息传递方式 | 逐步传递 | 选择性记忆 | 直接建立关联 |
| 大规模训练 | 较困难 | 较困难 | 适合 |

Transformer 的主要优势是**并行计算能力强、长距离依赖建模能力强、易于大规模扩展**。

---

# 三、Transformer 整体架构

原始 Transformer 由两个主要部分组成：

- **Encoder（编码器）**，负责理解输入信息。
- **Decoder（解码器）**，负责根据输入信息生成输出。

以机器翻译为例，将 `I love China` 翻译成“我爱中国”。

![翻译模型的编码器读取英文原文，解码器结合编码结果与已生成的中文词元，预测下一个词元。](assets/transformer/architecture.svg)

原始论文中的 Encoder 和 Decoder 都堆叠了 6 层。

现代大语言模型可能会堆叠几十层甚至上百层。

---

# 四、Transformer 的核心组成部分

理解 Transformer，重点掌握以下六个模块。

| 模块 | 英文 | 作用 |
|---|---|---|
| 词嵌入 | Embedding | 将词元转换为向量 |
| 位置编码 | Positional Encoding | 提供位置信息 |
| 自注意力 | Self-Attention | 学习词元之间的关联 |
| 多头注意力 | Multi-Head Attention | 从多个角度学习关联 |
| 前馈神经网络 | FFN | 对特征进行非线性变换 |
| 残差连接与层归一化 | Add & Norm | 帮助深层网络稳定训练 |

下面逐个介绍。

## 1. 词嵌入（Embedding）

计算机无法直接理解文字，需要先将文字转换成数字。

例如：

> 我爱中国

经过分词器（Tokenizer）处理，假设得到三个 Token。

| Token | Token ID | 向量表示（示意） |
|---|---:|---|
| 我 | 101 | [0.2, 0.5, 0.8, 0.1] |
| 爱 | 205 | [0.6, 0.3, 0.1, 0.9] |
| 中国 | 308 | [0.7, 0.2, 0.5, 0.4] |

Embedding 层通过查表，将 Token ID 映射为可学习的高维向量。

实际模型中的向量维度可能是 512、4096、8192 等。

假设输入长度为 *n*，向量维度为 *d*，那么输入矩阵为：

$$
X\in\mathbb{R}^{n\times d}
$$

## 2. 位置编码（Positional Encoding）

考虑下面两句话：

- 我喜欢你
- 你喜欢我

虽然包含的词相同，但语义完全不同。

基础自注意力机制本身无法充分区分词语的先后顺序，因此需要引入位置信息。

原始 Transformer 使用正弦、余弦函数进行位置编码。

$$
\mathrm{PE}_{(\mathrm{pos},2i)} = \sin\left(\frac{\mathrm{pos}}{10000^{2i/d}}\right)
$$

$$
\mathrm{PE}_{(\mathrm{pos},2i+1)} = \cos\left(\frac{\mathrm{pos}}{10000^{2i/d}}\right)
$$

最终输入为：

$$
X = \mathrm{Embedding}+\mathrm{PositionalEncoding}
$$

现代大语言模型也经常使用旋转位置编码（RoPE），通过旋转 Query 和 Key 向量引入相对位置信息。

---

# 五、Self-Attention 自注意力机制（最核心）

这是整个 Transformer 最值得理解的部分。

假设输入一句话：

> 小猫趴在垫子上，因为它很累。

当模型处理“它”这个词时，可以给其他词分配不同的注意力权重。

| 词语 | 注意力权重（假设） |
|---|---:|
| 小猫 | 60% |
| 趴 | 8% |
| 在 | 2% |
| 垫子 | 10% |
| 上 | 3% |
| 因为 | 2% |
| 它 | 5% |
| 很 | 3% |
| 累 | 7% |

模型可以通过较高的注意力权重，从“小猫”中获取更多信息。

这些权重是模型通过训练学习得到的。上表仅用于说明原理。

## 1. 理解 Q、K、V

Self-Attention 中有三个非常重要的概念。

| 名称 | 英文 | 通俗理解 |
|---|---|---|
| Q | Query（查询） | 我想找什么信息 |
| K | Key（键） | 我能匹配什么需求 |
| V | Value（值） | 我能提供什么内容 |

可以用搜索引擎来理解。

- **Q** 是你输入的搜索关键词。
- **K** 是每个网页用于匹配搜索需求的特征。
- **V** 是网页所提供的实际内容。

搜索需求和网页特征越匹配，该网页的内容就可能获得越高的权重。

在 Transformer 中，每个 Token 都会通过三个不同的权重矩阵生成自己的 Q、K、V。

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

其中 W<sub>Q</sub>、W<sub>K</sub>、W<sub>V</sub> 都是模型训练过程中学习的参数。

## 2. Attention 核心公式

这是 Transformer 中最重要的公式。

$$
\boxed{ \mathrm{Attention}(Q,K,V) = \mathrm{Softmax}\left(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}\right)V }
$$

看起来比较复杂，实际上可以拆成四步。

![Q 和 K 计算相似度，经缩放和 Softmax 得到权重，最后对 V 加权求和。](assets/transformer/scaled-dot-product.svg)

### 第一步，计算相关性

$$
S = QK^{\mathsf{T}}
$$

通过向量点积计算每个 Token 和其他 Token 的匹配程度。

### 第二步，缩放

$$
S' = \frac{QK^{\mathsf{T}}}{\sqrt{d_k}}
$$

其中 d<sub>k</sub> 是 Key 向量的维度。

除以 √d<sub>k</sub> 是为了避免点积数值随维度增大而过大，导致 Softmax 过于饱和，影响梯度传播。

### 第三步，Softmax 归一化

$$
A = \mathrm{Softmax}(S')
$$

将相关性分数转换为权重，每一行的权重之和为 1。

例如，一组缩放后的分数为：

$$
[3,2,1]
$$

经过 Softmax 后约为：

$$
[0.665,0.245,0.090]
$$

### 第四步，加权求和

$$
\mathrm{Output} = AV
$$

得到：

$$
\mathrm{Output} = 0.665V_1+0.245V_2+0.090V_3
$$

这样，每个 Token 都获得了一个融合上下文信息的新向量。

**一句话概括 Attention，就是通过 Q 和 K 计算应该关注谁，再根据权重从 V 中提取信息。**

---

# 六、多头注意力机制（Multi-Head Attention）

为什么需要多个注意力头？

因为一句话中可能同时存在多种关系。

例如：

> 小明昨天在北京买了一台电脑。

不同的注意力头可能学习不同类型的关联。

| 注意力头 | 可能关注的关系 |
|---|---|
| Head 1 | 小明 → 买（主谓关系） |
| Head 2 | 买 → 电脑（动宾关系） |
| Head 3 | 买 → 昨天（时间关系） |
| Head 4 | 买 → 北京（地点关系） |

实际训练中，每个头的功能由模型自行学习，并没有预先规定。

![四个注意力头并行处理输入，拼接各头的结果后做线性变换。](assets/transformer/multi-head.svg)

数学表达式为：

$$
\mathrm{head}_i = \mathrm{Attention}(XW_i^Q,XW_i^K,XW_i^V)
$$

$$
\mathrm{MultiHead}(X) = \mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)W^O
$$

以原始 Transformer Base 模型为例：

- 模型维度为 512
- 注意力头数为 8
- 每个头的维度为 64
- 拼接后的维度为 8 × 64 = 512

多个注意力头能够并行地从不同特征子空间提取信息。

---

# 七、前馈神经网络（FFN）

Attention 完成信息交互之后，还需要对信息进行进一步加工。

原始 Transformer 中的 FFN 由两个全连接层和一个激活函数组成。

$$
\mathrm{FFN}(x) = \mathrm{ReLU}(xW_1+b_1)W_2+b_2
$$

其结构如下：

![前馈网络将 512 维输入升至 2048 维，经过 ReLU 激活后降回 512 维。](assets/transformer/feed-forward.svg)

每个 Token 都独立经过同一套 FFN 参数。

可以这样理解两者的分工：

- **Attention** 负责不同 Token 之间的信息交流。
- **FFN** 负责每个 Token 内部的特征加工与变换。

现代大模型还经常使用 SwiGLU 等门控前馈网络。

---

# 八、残差连接与层归一化（Add & Norm）

## 1. 残差连接（Residual Connection）

$$
y = x+F(x)
$$

将原始输入与网络处理后的结果相加。

主要作用包括：

- 保留原始信息。
- 改善梯度传播。
- 使深层神经网络更容易训练。

## 2. 层归一化（Layer Normalization）

$$
\mathrm{LayerNorm}(x) = \gamma\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
$$

让特征的数值分布更加稳定，从而提高训练稳定性。

原始 Transformer 使用 Post-LN 结构。

$$
y = \mathrm{LayerNorm}(x+F(x))
$$

许多现代大模型采用 Pre-LN 结构，并经常使用 RMSNorm。

---

# 九、Encoder 和 Decoder 有什么区别？

## Encoder 编码器

主要负责理解输入内容，通常允许每个 Token 看到整个输入序列。

![自下而上读取编码器层。多头自注意力和前馈网络后各有一次残差连接与层归一化。](assets/transformer/encoder.svg)

## Decoder 解码器

原始 Transformer 的 Decoder 比 Encoder 多了交叉注意力机制，并且使用了掩码自注意力。

![自下而上读取解码器层。掩码自注意力之后，交叉注意力从编码器获取键和值，随后进入前馈网络。](assets/transformer/decoder.svg)

### 什么是 Masked Self-Attention？

假设模型正在学习生成：

> 我 爱 中国

预测下一个 Token 时，模型不能提前看到未来的答案。

因此需要使用因果掩码（Causal Mask）。

| 当前 Token | 我 | 爱 | 中国 |
|---|:---:|:---:|:---:|
| 我 | ✅ | ❌ | ❌ |
| 爱 | ✅ | ✅ | ❌ |
| 中国 | ✅ | ✅ | ✅ |

每个位置只能访问当前及之前的 Token。

### 什么是 Cross-Attention？

交叉注意力用于让 Decoder 获取 Encoder 编码后的信息。

- Q 来自 Decoder。
- K、V 来自 Encoder。

例如在翻译任务中，生成中文时需要关注对应的英文原文。

---

# 十、Transformer 和 GPT、BERT 的关系

目前主流的 Transformer 模型可以分为三大类。

| 对比项 | Encoder-only | Decoder-only | Encoder-Decoder |
|---|---|---|---|
| 代表模型 | BERT | GPT、LLaMA、Qwen | T5、BART |
| 注意力方式 | 双向注意力 | 因果注意力 | 双向 + 因果 + 交叉注意力 |
| 主要能力 | 语义理解 | 自回归生成 | 序列转换 |
| 常见任务 | 分类、检索 | 对话、写作、代码生成 | 翻译、摘要 |

现在主流的生成式大语言模型，大多采用 **Decoder-only Transformer** 架构。

这类架构通常去掉了原始 Transformer 中的 Encoder 和对应的 Cross-Attention。

---

# 十一、ChatGPT 是如何生成文字的？

以一个简化的 GPT 类模型为例。

用户输入：

> 中国的首都是

模型对下一个 Token 进行概率预测。

| 候选 Token | 概率（示意） |
|---|---:|
| 北京 | 95% |
| 上海 | 2% |
| 南京 | 1% |
| 其他 | 2% |

选出“北京”之后，将它加入上下文，继续预测下一个 Token。

![模型先预测“北京”，将它加入上下文后再预测句号，得到“中国的首都是北京。”](assets/transformer/generation.svg)

不断重复这一过程，直到生成结束标记或达到其他停止条件。

这个过程称为**自回归生成（Autoregressive Generation）**。

需要注意，Transformer 在训练时可以并行处理多个位置，而自回归推理时仍然需要逐步生成 Token。

---

# 十二、用 PyTorch 实现最简单的 Attention

只需要几行代码就可以实现核心计算。

```python
import torch
import torch.nn.functional as F
import math


def attention(Q, K, V):
    # 获取 Key 的维度
    d_k = K.size(-1)

    # 1. 计算注意力分数
    scores = Q @ K.transpose(-2, -1)

    # 2. 缩放
    scores = scores / math.sqrt(d_k)

    # 3. 计算注意力权重
    weights = F.softmax(scores, dim=-1)

    # 4. 加权求和
    output = weights @ V

    return output, weights


# 假设有5个Token，每个向量维度为64
Q = torch.randn(5, 64)
K = torch.randn(5, 64)
V = torch.randn(5, 64)

output, weights = attention(Q, K, V)

print(output.shape)   # [5, 64]
print(weights.shape)  # [5, 5]
```

其中，`5 × 5` 的注意力权重矩阵描述了 5 个 Token 之间的两两关注关系。

这里省略了可学习的 Q、K、V 投影层以及掩码等部分。

---

# 十三、Transformer 有什么缺点？

Transformer 虽然强大，但也有明显的局限性。

| 问题 | 原因 | 常见优化技术 |
|---|---|---|
| 长文本计算量大 | 标准自注意力计算量随序列长度平方增长 | 稀疏注意力、滑动窗口 |
| 显存消耗大 | 注意力中间结果和模型参数占用显存 | FlashAttention、量化 |
| 自回归生成速度受限 | 需要逐步预测 Token | KV Cache、推测解码 |
| 长上下文处理困难 | 位置泛化和信息利用存在挑战 | RoPE 扩展、长上下文训练 |
| 训练成本高 | 参数量和训练数据规模大 | MoE、混合精度训练 |

对于标准全注意力机制，其注意力计算复杂度为：

$$
\mathcal{O}(n^2 d)
$$

当向量维度固定时，输入长度增加 10 倍，注意力部分的计算量就会增加到约 100 倍。

---

# 十四、总结

如果把 Transformer 比作一个团队协作系统，可以这样理解：

| 模块 | 类比 |
|---|---|
| Tokenizer | 将文字拆分成基本单元 |
| Embedding | 为每个成员建立数字档案 |
| 位置编码 | 标记每个成员所在的位置 |
| Query | 我需要什么信息 |
| Key | 我有哪些可供匹配的特征 |
| Value | 我能提供什么信息 |
| Attention | 按照相关程度汇集信息 |
| Multi-Head | 从多个角度分析问题 |
| FFN | 对获取的信息进行加工 |
| 残差连接 | 保留之前的信息 |
| Softmax | 将分数转换成概率分布 |

**学习 Transformer 最重要的是理解三个核心问题：**

1. **Q、K、V 是如何产生的？**
2. **Self-Attention 是如何实现上下文信息交互的？**
3. **Decoder 是如何通过预测下一个 Token 来生成文本的？**

掌握这三点，就基本理解了现代大语言模型的核心工作原理。

原始论文：[Attention Is All You Need（2017）](https://arxiv.org/abs/1706.03762)。
