<div align="center">

# Sutskever 的 AI 阅读清单

**Ilya Sutskever 推荐的 30 篇基础论文 + 完整代码实现套件**

**掌握现代 AI 90% 的核心内容**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![实现](https://img.shields.io/badge/实现-30%2F30-brightgreen)](https://github.com/pageman/sutskever-30-implementations)
[![覆盖率](https://img.shields.io/badge/覆盖率-100%25-blue)](https://github.com/pageman/sutskever-30-implementations)
[![Python](https://img.shields.io/badge/Python-仅NumPy-yellow)](https://numpy.org/)

_"如果你真的学会了所有这些，你就会知道今天 90% 的重要内容。"_
— **Ilya Sutskever** (OpenAI 联合创始人，前首席科学家)

[关于本项目](#关于本项目) • [阅读路线图](#阅读路线图) • [完整实现列表](#完整实现列表) • [快速开始](#快速开始) • [学习路径](#学习路径)

</div>

---

## 关于本项目

在与 **John Carmack**（传奇游戏开发者和 AI 研究员）的一次对话中，**Ilya Sutskever** 分享了一份精心策划的阅读清单，包含约 30 篇基础论文、博客文章和资源，这些内容构成了现代深度学习和人工智能的支柱。

这个仓库整合了两个核心部分：

### 📚 阅读清单部分（ilya-sutskever-ai-reading-list）
完整的论文阅读清单，包含：
- 30 篇精选论文和资源的详细介绍
- 按难度和主题组织的学习路线
- 每篇论文的背景说明和重要性分析
- 中文翻译的完整说明

### 💻 代码实现部分（sutskever-30-implementations）
所有 30 篇论文的完整代码实现：
- **进度**: 30/30 篇论文 (100%) ✅ 完成！
- **纯 NumPy 实现**：无深度学习框架，便于理解核心原理
- **可立即运行**：每个 notebook 都包含合成数据
- **详细注释**：大量可视化和说明
- **交互式学习**：在 Jupyter notebook 中运行

### 为什么这份清单重要

与大多数无限增长的 AI 阅读清单不同，Sutskever 的清单有意保持精简。"90% 的重要内容"这一理念意味着这些论文以最少的冗余提供最大的洞察力。掌握这些内容，你将拥有一个能够：

- ✅ 从零开始理解和实现现代架构
- ✅ 自信地阅读前沿研究论文
- ✅ 在自己的工作中做出明智的架构决策
- ✅ 掌握为什么方法有效的理论基础

---

## 阅读路线图

这个路线图按照难度和学习目标组织了清单内容。每个路径都建立在前一个知识的基础上，所以请按照顺序学习，除非你已经具备先决条件。

### 初级路径

**先决条件**: 基础编程、微积分和线性代数
**目标**: 理解什么是神经网络以及它们如何工作
**时间投入**: 4-6 周

1. **CS231n: 用于视觉识别的卷积神经网络**
   斯坦福大学的传奇课程。从这里开始，这是深度学习基础的最佳入门，涵盖了从反向传播到 CNN 的所有内容。
   [课程网站](https://cs231n.github.io/) | [实现](./sutskever-30-implementations/26_cs231n_cnn_fundamentals.ipynb)

2. **RNN 的惊人有效性** — _Andrej Karpathy_
   通过代码直观地介绍循环神经网络。在深入探讨 RNN 如何工作之前，先展示了它们能做什么。
   [博客文章](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) | [实现](./sutskever-30-implementations/02_char_rnn_karpathy.ipynb)

3. **理解 LSTM 网络** — _Christopher Olah_
   有史以来最清晰的 LSTM 可视化解释。理解序列建模的必读内容。
   [博客文章](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) | [实现](./sutskever-30-implementations/03_lstm_understanding.ipynb)

4. **带注释的 Transformer** — _Harvard NLP_
   "Attention is All You Need"的逐行实现，包含完整的可运行代码。通过构建来学习。
   [博客文章](https://nlp.seas.harvard.edu/2018/04/03/attention.html) | [实现](./sutskever-30-implementations/13_attention_is_all_you_need.ipynb)

5. **使用深度卷积神经网络进行 ImageNet 分类** (AlexNet)
   2012 年开启深度学习革命的论文。理解这篇论文将为后续所有内容提供背景。
   [论文](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) | [实现](./sutskever-30-implementations/07_alexnet_cnn.ipynb)

### 中级路径

**先决条件**: 完成初级路径或具备同等知识
**目标**: 掌握核心架构和注意力机制
**时间投入**: 6-8 周

6. **用于图像识别的深度残差学习** (ResNet)
   跳跃连接通过实现 100+ 层的网络彻底改变了深度学习。这是使现代深度学习成为可能的论文。
   [arXiv](https://arxiv.org/abs/1512.03385) | [实现](./sutskever-30-implementations/10_resnet_deep_residual.ipynb)

7. **Attention Is All You Need（注意力就是你所需的全部）**
   驱动 GPT、BERT 和大多数现代语言模型的 Transformer 架构。有史以来最有影响力的 ML 论文之一。
   [arXiv](https://arxiv.org/abs/1706.03762) | [实现](./sutskever-30-implementations/13_attention_is_all_you_need.ipynb)

8. **通过联合学习对齐和翻译进行神经机器翻译**
   引入注意力机制的论文。理解 Transformer 的必读内容。
   [arXiv](https://arxiv.org/abs/1409.0473) | [实现](./sutskever-30-implementations/14_bahdanau_attention.ipynb)

9. **指针网络**
   如何使用神经网络处理可变长度输出和组合优化问题。
   [arXiv](https://arxiv.org/abs/1506.03134) | [实现](./sutskever-30-implementations/06_pointer_networks.ipynb)

10. **循环神经网络正则化**
    对 RNN 应用 dropout 的正确方法。简短但对实际实现至关重要。
    [arXiv](https://arxiv.org/abs/1409.2329) | [实现](./sutskever-30-implementations/04_rnn_regularization.ipynb)

11. **使用循环神经网络生成序列**
    Alex Graves 关于使用 RNN 生成序列的杰作。介绍了混合密度网络，并展示了如何生成手写和文本。
    [arXiv](https://arxiv.org/abs/1308.0850) | [实现](./sutskever-30-implementations/02_char_rnn_karpathy.ipynb)

12. **关于训练循环神经网络的困难**
    解释了 RNN 中的梯度消失/爆炸问题，并引入了梯度裁剪。理解 RNN 训练挑战的必读内容。
    [arXiv](https://arxiv.org/abs/1211.5063) | [实现](./sutskever-30-implementations/03_lstm_understanding.ipynb)

13. **深度残差网络中的恒等映射**
    通过精确分析跳跃连接如何工作来改进 ResNet。对架构设计很重要。
    [arXiv](https://arxiv.org/abs/1603.05027) | [实现](./sutskever-30-implementations/15_identity_mappings_resnet.ipynb)

14. **顺序很重要：用于集合的序列到序列模型**
    使用序列模型处理无序数据。对重要问题的巧妙解决方案。
    [arXiv](https://arxiv.org/abs/1511.06391) | [实现](./sutskever-30-implementations/08_seq2seq_for_sets.ipynb)

15. **通过扩张卷积进行多尺度上下文聚合**
    无需池化的高效感受野。语义分割和密集预测的关键技术。
    [arXiv](https://arxiv.org/abs/1511.07122) | [实现](./sutskever-30-implementations/11_dilated_convolutions.ipynb)

### 高级路径

**先决条件**: 对中级路径的架构有深入理解
**目标**: 探索新颖的架构和高级训练技术
**时间投入**: 8-10 周

16. **神经图灵机**
    将神经网络与外部存储器相结合。可微分编程的开创性工作。
    [arXiv](https://arxiv.org/abs/1410.5401) | [实现](./sutskever-30-implementations/20_neural_turing_machine.ipynb)

17. **用于关系推理的简单神经网络模块**
    如何推理对象之间的关系。实现组合理解。
    [arXiv](https://arxiv.org/abs/1706.01427) | [实现](./sutskever-30-implementations/16_relational_reasoning.ipynb)

18. **关系循环神经网络**
    通过关系归纳偏置增强 RNN 以改进推理能力。
    [arXiv](https://arxiv.org/abs/1806.01822) | [实现](./sutskever-30-implementations/18_relational_rnn.ipynb)

19. **变分有损自编码器**
    具有层次潜在变量的高级生成建模。
    [arXiv](https://arxiv.org/abs/1611.02731) | [实现](./sutskever-30-implementations/17_variational_autoencoder.ipynb)

20. **GPipe: 使用流水线并行高效训练巨型神经网络**
    如何训练无法放入单个 GPU 的模型。理解现代大规模训练的必读内容。
    [arXiv](https://arxiv.org/abs/1811.06965) | [实现](./sutskever-30-implementations/09_gpipe.ipynb)

21. **Deep Speech 2: 英语和普通话的端到端语音识别**
    使用 RNN 进行端到端语音识别。展示如何将深度学习应用于实际音频问题。
    [arXiv](https://arxiv.org/abs/1512.02595) | [实现](./sutskever-30-implementations/21_ctc_speech.ipynb)

22. **神经量子化学**
    用于分子性质预测的深度学习。深度学习超越传统 ML 领域的例子。
    [arXiv](https://arxiv.org/abs/1704.01212) | [实现](./sutskever-30-implementations/12_graph_neural_networks.ipynb)

23. **机器学习：高息技术债务信用卡**
    ML 系统工程的必读内容。讨论了生产环境中 ML 系统的隐性成本和长期维护挑战。
    [PDF](https://research.google/pubs/pub43146/)

### 理论与基础

**先决条件**: 强大的数学背景，熟悉信息论
**目标**: 理解深度学习为何有效的理论基础
**时间投入**: 10-12 周（可与其他路径并行完成）

24. **复杂动力学第一定律** — _Scott Aaronson_
    理解物理系统中复杂性的理论框架。为学习和压缩提供深刻洞察。
    [博客文章](https://scottaaronson.blog/?p=762) | [实现](./sutskever-30-implementations/01_complexity_dynamics.ipynb)

25. **量化封闭系统中复杂性的兴衰：咖啡自动机**
    将关于复杂性的直觉形式化。对于理解神经网络能学到什么和不能学到什么很重要。
    [arXiv](https://arxiv.org/abs/1306.6730) | [实现](./sutskever-30-implementations/19_coffee_automaton.ipynb)

26. **神经语言模型的缩放定律**
    模型性能如何随算力、数据和参数缩放。理解现代 AI 能力和局限性的必读内容。
    [arXiv](https://arxiv.org/abs/2001.08361) | [实现](./sutskever-30-implementations/22_scaling_laws.ipynb)

27. **最小描述长度原理教程介绍**
    压缩和学习是同一枚硬币的两面。许多 ML 算法的基本原理。
    [arXiv](https://arxiv.org/abs/math/0406077) | [实现](./sutskever-30-implementations/23_mdl_principle.ipynb)

28. **通过最小化权重的描述长度保持神经网络简单**
    将 MDL 应用于神经网络。形式化的奥卡姆剃刀。
    [PDF](https://www.cs.toronto.edu/~fritz/absps/colt93.pdf) | [实现](./sutskever-30-implementations/05_neural_network_pruning.ipynb)

### 博士级别

**先决条件**: 以上所有内容，以及认真的投入
**目标**: 达到深入的理论理解
**时间投入**: 数月

29. **机器超级智能** — _Shane Legg_
    关于智能形式理论和人工通用智能的博士论文。内容密集但收获丰富。
    [PDF](http://www.vetta.org/documents/Machine_Super_Intelligence.pdf) | [实现](./sutskever-30-implementations/24_machine_super_intelligence.ipynb)

30. **Kolmogorov 复杂性及其应用导论** (第 7 章，第 434 页及以后)
    信息、随机性和学习的数学基础。具有挑战性但非常重要。
    [PDF](https://www.lirmm.fr/~ashen/kolmbook-eng-scan.pdf) | [实现](./sutskever-30-implementations/25_kolmogorov_complexity.ipynb)

---

## 完整实现列表

### 基础概念（论文 1-5）

| # | 论文 | Notebook | 关键概念 |
|---|-------|----------|--------------|
| 1 | 复杂动力学第一定律 | ✅ [`01_complexity_dynamics.ipynb`](./sutskever-30-implementations/01_complexity_dynamics.ipynb) | 熵、复杂性增长、细胞自动机 |
| 2 | RNN 的惊人有效性 | ✅ [`02_char_rnn_karpathy.ipynb`](./sutskever-30-implementations/02_char_rnn_karpathy.ipynb) | 字符级模型、RNN 基础、文本生成 |
| 3 | 理解 LSTM 网络 | ✅ [`03_lstm_understanding.ipynb`](./sutskever-30-implementations/03_lstm_understanding.ipynb) | 门控、长期记忆、梯度流 |
| 4 | RNN 正则化 | ✅ [`04_rnn_regularization.ipynb`](./sutskever-30-implementations/04_rnn_regularization.ipynb) | 序列的 Dropout、变分 dropout |
| 5 | 保持神经网络简单 | ✅ [`05_neural_network_pruning.ipynb`](./sutskever-30-implementations/05_neural_network_pruning.ipynb) | MDL 原理、权重剪枝、90%+ 稀疏性 |

### 架构与机制（论文 6-15）

| # | 论文 | Notebook | 关键概念 |
|---|-------|----------|--------------|
| 6 | 指针网络 | ✅ [`06_pointer_networks.ipynb`](./sutskever-30-implementations/06_pointer_networks.ipynb) | 注意力作为指针、组合问题 |
| 7 | ImageNet/AlexNet | ✅ [`07_alexnet_cnn.ipynb`](./sutskever-30-implementations/07_alexnet_cnn.ipynb) | CNN、卷积、数据增强 |
| 8 | 顺序很重要：用于集合的 Seq2Seq | ✅ [`08_seq2seq_for_sets.ipynb`](./sutskever-30-implementations/08_seq2seq_for_sets.ipynb) | 集合编码、排列不变性、注意力池化 |
| 9 | GPipe | ✅ [`09_gpipe.ipynb`](./sutskever-30-implementations/09_gpipe.ipynb) | 流水线并行、微批处理、重计算 |
| 10 | 深度残差学习 (ResNet) | ✅ [`10_resnet_deep_residual.ipynb`](./sutskever-30-implementations/10_resnet_deep_residual.ipynb) | 跳跃连接、梯度高速公路 |
| 11 | 扩张卷积 | ✅ [`11_dilated_convolutions.ipynb`](./sutskever-30-implementations/11_dilated_convolutions.ipynb) | 感受野、多尺度 |
| 12 | 神经消息传递 (GNN) | ✅ [`12_graph_neural_networks.ipynb`](./sutskever-30-implementations/12_graph_neural_networks.ipynb) | 图网络、消息传递 |
| 13 | **Attention Is All You Need** | ✅ [`13_attention_is_all_you_need.ipynb`](./sutskever-30-implementations/13_attention_is_all_you_need.ipynb) | Transformer、自注意力、多头 |
| 14 | 神经机器翻译 | ✅ [`14_bahdanau_attention.ipynb`](./sutskever-30-implementations/14_bahdanau_attention.ipynb) | Seq2seq、Bahdanau 注意力 |
| 15 | ResNet 中的恒等映射 | ✅ [`15_identity_mappings_resnet.ipynb`](./sutskever-30-implementations/15_identity_mappings_resnet.ipynb) | 预激活、梯度流 |

### 高级主题（论文 16-22）

| # | 论文 | Notebook | 关键概念 |
|---|-------|----------|--------------|
| 16 | 关系推理 | ✅ [`16_relational_reasoning.ipynb`](./sutskever-30-implementations/16_relational_reasoning.ipynb) | 关系网络、成对函数 |
| 17 | **变分有损自编码器** | ✅ [`17_variational_autoencoder.ipynb`](./sutskever-30-implementations/17_variational_autoencoder.ipynb) | VAE、ELBO、重参数化技巧 |
| 18 | **关系 RNN** | ✅ [`18_relational_rnn.ipynb`](./sutskever-30-implementations/18_relational_rnn.ipynb) | 关系记忆、多头自注意力、手动反向传播（~1100 行） |
| 19 | 咖啡自动机 | ✅ [`19_coffee_automaton.ipynb`](./sutskever-30-implementations/19_coffee_automaton.ipynb) | 不可逆性、熵、时间之箭、Landauer 原理 |
| 20 | **神经图灵机** | ✅ [`20_neural_turing_machine.ipynb`](./sutskever-30-implementations/20_neural_turing_machine.ipynb) | 外部存储器、可微分寻址 |
| 21 | Deep Speech 2 (CTC) | ✅ [`21_ctc_speech.ipynb`](./sutskever-30-implementations/21_ctc_speech.ipynb) | CTC 损失、语音识别 |
| 22 | **缩放定律** | ✅ [`22_scaling_laws.ipynb`](./sutskever-30-implementations/22_scaling_laws.ipynb) | 幂律、计算最优训练 |

### 理论与元学习（论文 23-30）

| # | 论文 | Notebook | 关键概念 |
|---|-------|----------|--------------|
| 23 | MDL 原理 | ✅ [`23_mdl_principle.ipynb`](./sutskever-30-implementations/23_mdl_principle.ipynb) | 信息论、模型选择、压缩 |
| 24 | **机器超级智能** | ✅ [`24_machine_super_intelligence.ipynb`](./sutskever-30-implementations/24_machine_super_intelligence.ipynb) | 通用 AI、AIXI、Solomonoff 归纳、智能度量、自我改进 |
| 25 | Kolmogorov 复杂性 | ✅ [`25_kolmogorov_complexity.ipynb`](./sutskever-30-implementations/25_kolmogorov_complexity.ipynb) | 压缩、算法随机性、通用先验 |
| 26 | **CS231n：用于视觉识别的 CNN** | ✅ [`26_cs231n_cnn_fundamentals.ipynb`](./sutskever-30-implementations/26_cs231n_cnn_fundamentals.ipynb) | 图像分类流程、kNN/线性/NN/CNN、反向传播、优化、照料神经网络 |
| 27 | 多标记预测 | ✅ [`27_multi_token_prediction.ipynb`](./sutskever-30-implementations/27_multi_token_prediction.ipynb) | 多个未来标记、样本效率、快 2-3 倍 |
| 28 | 密集段落检索 | ✅ [`28_dense_passage_retrieval.ipynb`](./sutskever-30-implementations/28_dense_passage_retrieval.ipynb) | 双编码器、MIPS、批内负样本 |
| 29 | 检索增强生成 | ✅ [`29_rag.ipynb`](./sutskever-30-implementations/29_rag.ipynb) | RAG-Sequence、RAG-Token、知识检索 |
| 30 | Lost in the Middle | ✅ [`30_lost_in_middle.ipynb`](./sutskever-30-implementations/30_lost_in_middle.ipynb) | 位置偏差、长上下文、U 形曲线 |

---

## 快速开始

### 安装依赖

```bash
# 克隆仓库
git clone https://github.com/xiongwenxin123/ai-reading-list.git
cd ai-reading-list

# 安装依赖
pip install numpy matplotlib scipy jupyter

# 启动 Jupyter notebook
jupyter notebook
```

### 推荐入门顺序

**如果你是深度学习初学者**：
1. 从 [`26_cs231n_cnn_fundamentals.ipynb`](./sutskever-30-implementations/26_cs231n_cnn_fundamentals.ipynb) 开始 - 了解 CNN 基础
2. 运行 [`02_char_rnn_karpathy.ipynb`](./sutskever-30-implementations/02_char_rnn_karpathy.ipynb) - 学习 RNN
3. 深入 [`03_lstm_understanding.ipynb`](./sutskever-30-implementations/03_lstm_understanding.ipynb) - 理解 LSTM
4. 掌握 [`13_attention_is_all_you_need.ipynb`](./sutskever-30-implementations/13_attention_is_all_you_need.ipynb) - Transformer 核心架构

**如果你已经有基础**：
- 直接查看感兴趣的论文对应的 notebook
- 每个 notebook 都可以独立运行

---

## 学习路径

### 初学者路径（从这里开始！）
1. **字符级 RNN** ([`02_char_rnn_karpathy.ipynb`](./sutskever-30-implementations/02_char_rnn_karpathy.ipynb)) - 学习基本 RNN
2. **LSTM** ([`03_lstm_understanding.ipynb`](./sutskever-30-implementations/03_lstm_understanding.ipynb)) - 理解门控机制
3. **CNN** ([`07_alexnet_cnn.ipynb`](./sutskever-30-implementations/07_alexnet_cnn.ipynb)) - 计算机视觉基础
4. **ResNet** ([`10_resnet_deep_residual.ipynb`](./sutskever-30-implementations/10_resnet_deep_residual.ipynb)) - 跳跃连接
5. **VAE** ([`17_variational_autoencoder.ipynb`](./sutskever-30-implementations/17_variational_autoencoder.ipynb)) - 生成模型

### 中级路径
6. **RNN 正则化** ([`04_rnn_regularization.ipynb`](./sutskever-30-implementations/04_rnn_regularization.ipynb)) - 更好的训练
7. **Bahdanau 注意力** ([`14_bahdanau_attention.ipynb`](./sutskever-30-implementations/14_bahdanau_attention.ipynb)) - 注意力基础
8. **指针网络** ([`06_pointer_networks.ipynb`](./sutskever-30-implementations/06_pointer_networks.ipynb)) - 注意力作为选择
9. **集合的 Seq2Seq** ([`08_seq2seq_for_sets.ipynb`](./sutskever-30-implementations/08_seq2seq_for_sets.ipynb)) - 排列不变性
10. **CS231n** ([`26_cs231n_cnn_fundamentals.ipynb`](./sutskever-30-implementations/26_cs231n_cnn_fundamentals.ipynb)) - 完整视觉流程（kNN → CNN）
11. **GPipe** ([`09_gpipe.ipynb`](./sutskever-30-implementations/09_gpipe.ipynb)) - 大模型的流水线并行
12. **Transformer** ([`13_attention_is_all_you_need.ipynb`](./sutskever-30-implementations/13_attention_is_all_you_need.ipynb)) - 现代架构
13. **扩张卷积** ([`11_dilated_convolutions.ipynb`](./sutskever-30-implementations/11_dilated_convolutions.ipynb)) - 感受野
14. **缩放定律** ([`22_scaling_laws.ipynb`](./sutskever-30-implementations/22_scaling_laws.ipynb)) - 理解规模

### 高级路径
15. **预激活 ResNet** ([`15_identity_mappings_resnet.ipynb`](./sutskever-30-implementations/15_identity_mappings_resnet.ipynb)) - 架构细节
16. **图神经网络** ([`12_graph_neural_networks.ipynb`](./sutskever-30-implementations/12_graph_neural_networks.ipynb)) - 图学习
17. **关系网络** ([`16_relational_reasoning.ipynb`](./sutskever-30-implementations/16_relational_reasoning.ipynb)) - 关系推理
18. **神经图灵机** ([`20_neural_turing_machine.ipynb`](./sutskever-30-implementations/20_neural_turing_machine.ipynb)) - 外部存储器
19. **CTC 损失** ([`21_ctc_speech.ipynb`](./sutskever-30-implementations/21_ctc_speech.ipynb)) - 语音识别
20. **密集检索** ([`28_dense_passage_retrieval.ipynb`](./sutskever-30-implementations/28_dense_passage_retrieval.ipynb)) - 语义搜索
21. **RAG** ([`29_rag.ipynb`](./sutskever-30-implementations/29_rag.ipynb)) - 检索增强生成
22. **Lost in the Middle** ([`30_lost_in_middle.ipynb`](./sutskever-30-implementations/30_lost_in_middle.ipynb)) - 长上下文分析

### 理论与基础
23. **MDL 原理** ([`23_mdl_principle.ipynb`](./sutskever-30-implementations/23_mdl_principle.ipynb)) - 通过压缩进行模型选择
24. **Kolmogorov 复杂性** ([`25_kolmogorov_complexity.ipynb`](./sutskever-30-implementations/25_kolmogorov_complexity.ipynb)) - 随机性与信息
25. **复杂动力学** ([`01_complexity_dynamics.ipynb`](./sutskever-30-implementations/01_complexity_dynamics.ipynb)) - 熵与涌现
26. **咖啡自动机** ([`19_coffee_automaton.ipynb`](./sutskever-30-implementations/19_coffee_automaton.ipynb)) - 深入探讨不可逆性
27. **机器超级智能** ([`24_machine_super_intelligence.ipynb`](./sutskever-30-implementations/24_machine_super_intelligence.ipynb)) - 通用 AI 理论

---

## 核心洞察

### 架构演进
- **RNN → LSTM**: 门控机制解决梯度消失
- **普通网络 → ResNet**: 跳跃连接实现深度
- **RNN → Transformer**: 注意力机制实现并行化
- **固定词表 → 指针网络**: 输出可以引用输入

### 基本机制
- **注意力机制**: 可微分的选择机制
- **残差连接**: 梯度高速公路
- **门控**: 学习信息流控制
- **外部存储器**: 将存储与计算分离

### 训练洞察
- **缩放定律**: 性能随规模可预测地改进
- **正则化**: Dropout、权重衰减、数据增强
- **优化**: 梯度裁剪、学习率调度
- **计算最优**: 平衡模型大小和训练数据

### 理论基础
- **信息论**: 压缩、熵、MDL
- **复杂性**: Kolmogorov 复杂性、幂律
- **生成建模**: VAE、ELBO、潜在空间
- **存储器**: 可微分数据结构

---

## 实现理念

### 为什么只用 NumPy？

这些实现有意避免使用 PyTorch/TensorFlow，以便：
- **加深理解**: 看看框架抽象了什么
- **教育清晰度**: 没有魔法，每个操作都是显式的
- **核心概念**: 关注算法，而不是框架 API
- **可迁移的知识**: 原则适用于任何框架

### 合成数据方法

每个 notebook 生成自己的数据，以便：
- **立即执行**: 无需下载数据集
- **受控实验**: 理解简单情况下的行为
- **概念专注**: 数据不会掩盖算法
- **快速迭代**: 立即修改和重新运行

---

## 扩展与后续步骤

### 在这些实现基础上构建

理解核心概念后，尝试：

1. **扩大规模**: 在 PyTorch/JAX 中为真实数据集实现
2. **组合技术**: 例如，ResNet + 注意力
3. **现代变体**:
   - RNN → GRU → Transformer
   - VAE → β-VAE → VQ-VAE
   - ResNet → ResNeXt → EfficientNet
4. **应用**: 应用于实际问题

### 研究方向

Sutskever 30 指向：
- 扩展（更大的模型、更多数据）
- 效率（稀疏模型、量化）
- 能力（推理、多模态）
- 理解（可解释性、理论）

---

## 资源

### 原始论文
完整引用和链接请参阅 [IMPLEMENTATION_TRACKS.md](./sutskever-30-implementations/IMPLEMENTATION_TRACKS.md)

### 延伸阅读
- [Ilya Sutskever 的阅读清单 (GitHub)](https://github.com/dzyim/ilya-sutskever-recommended-reading)
- [Aman 的 AI 日志 - Sutskever 30 入门](https://aman.ai/primers/ai/top-30-papers/)
- [带注释的 Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)
- [Andrej Karpathy 的博客](http://karpathy.github.io/)

### 课程
- Stanford CS231n: 卷积神经网络
- Stanford CS224n: 深度学习自然语言处理
- MIT 6.S191: 深度学习导论

---

## 贡献

我们欢迎社区贡献！当人们分享他们的见解和实现时，这个仓库会变得更好。

### 如何贡献

**论文摘要**: 用清晰易懂的语言撰写简洁的摘要（300-500 字），解释关键思想。

**代码实现**: 分享干净、文档完善的实现，并附上你的仓库链接。

**学习笔记**: 贡献你的笔记、图表或帮助你理解困难概念的说明。

**修复问题**: 报告损坏的链接、描述错误或提出改进建议。

**翻译**: 帮助让这个资源对非英语使用者可访问。

---

## 许可证

这份策划清单和实现套件可在 [MIT License](LICENSE) 下获得。

个别论文和资源受其各自许可证和版权的约束。

---

## 致谢

- **Ilya Sutskever**: 策划了这个必读清单并与社区分享
- **John Carmack**: 的对话使这份清单受到公众关注
- **所有研究人员**: 撰写了这些基础论文
- **贡献者**: 帮助维护和改进这个仓库
- **AI/ML 社区**: 在这些基础上继续发展

---

<div align="center">

**[⬆ 返回顶部](#sutskever-的-ai-阅读清单)**

**"如果你真的学会了所有这些，你就会知道今天 90% 的重要内容。"** — Ilya Sutskever

学习愉快！🚀

</div>
