# Sutskever 30 - 完整实现套件

**Ilya Sutskever 推荐的 30 篇基础论文的综合玩具实现**

[![实现](https://img.shields.io/badge/实现-30%2F30-brightgreen)](https://github.com/pageman/sutskever-30-implementations)
[![覆盖率](https://img.shields.io/badge/覆盖率-100%25-blue)](https://github.com/pageman/sutskever-30-implementations)
[![Python](https://img.shields.io/badge/Python-仅NumPy-yellow)](https://numpy.org/)

## 概述

这个仓库包含了 Ilya Sutskever 著名阅读清单中论文的详细、教育性实现——他告诉 John Carmack 这份收藏能教会你深度学习中"90% 的重要内容"。

**进度: 30/30 篇论文 (100%) - 完成! 🎉**

每个实现:
- ✅ 仅使用 NumPy(无深度学习框架),以获得教育清晰度
- ✅ 包含合成/自举数据,可立即执行
- ✅ 提供大量可视化和说明
- ✅ 展示每篇论文的核心概念
- ✅ 在 Jupyter notebook 中运行,便于交互式学习

## 快速开始

```bash
# 导航到目录
cd sutskever-30-implementations

# 安装依赖
pip install numpy matplotlib scipy

# 运行任何 notebook
jupyter notebook 02_char_rnn_karpathy.ipynb
```

## Sutskever 30 论文

### 基础概念(论文 1-5)

| # | 论文 | Notebook | 关键概念 |
|---|-------|----------|--------------|
| 1 | 复杂动力学第一定律 | ✅ `01_complexity_dynamics.ipynb` | 熵、复杂性增长、细胞自动机 |
| 2 | RNN 的惊人有效性 | ✅ `02_char_rnn_karpathy.ipynb` | 字符级模型、RNN 基础、文本生成 |
| 3 | 理解 LSTM 网络 | ✅ `03_lstm_understanding.ipynb` | 门控、长期记忆、梯度流 |
| 4 | RNN 正则化 | ✅ `04_rnn_regularization.ipynb` | 序列的 Dropout、变分 dropout |
| 5 | 保持神经网络简单 | ✅ `05_neural_network_pruning.ipynb` | MDL 原理、权重剪枝、90%+ 稀疏性 |

### 架构与机制(论文 6-15)

| # | 论文 | Notebook | 关键概念 |
|---|-------|----------|--------------|
| 6 | 指针网络 | ✅ `06_pointer_networks.ipynb` | 注意力作为指针、组合问题 |
| 7 | ImageNet/AlexNet | ✅ `07_alexnet_cnn.ipynb` | CNN、卷积、数据增强 |
| 8 | 顺序很重要:用于集合的 Seq2Seq | ✅ `08_seq2seq_for_sets.ipynb` | 集合编码、排列不变性、注意力池化 |
| 9 | GPipe | ✅ `09_gpipe.ipynb` | 流水线并行、微批处理、重计算 |
| 10 | 深度残差学习 (ResNet) | ✅ `10_resnet_deep_residual.ipynb` | 跳跃连接、梯度高速公路 |
| 11 | 扩张卷积 | ✅ `11_dilated_convolutions.ipynb` | 感受野、多尺度 |
| 12 | 神经消息传递 (GNN) | ✅ `12_graph_neural_networks.ipynb` | 图网络、消息传递 |
| 13 | **Attention Is All You Need** | ✅ `13_attention_is_all_you_need.ipynb` | Transformer、自注意力、多头 |
| 14 | 神经机器翻译 | ✅ `14_bahdanau_attention.ipynb` | Seq2seq、Bahdanau 注意力 |
| 15 | ResNet 中的恒等映射 | ✅ `15_identity_mappings_resnet.ipynb` | 预激活、梯度流 |

### 高级主题(论文 16-22)

| # | 论文 | Notebook | 关键概念 |
|---|-------|----------|--------------|
| 16 | 关系推理 | ✅ `16_relational_reasoning.ipynb` | 关系网络、成对函数 |
| 17 | **变分有损自编码器** | ✅ `17_variational_autoencoder.ipynb` | VAE、ELBO、重参数化技巧 |
| 18 | **关系 RNN** | ✅ `18_relational_rnn.ipynb` | 关系记忆、多头自注意力、手动反向传播(~1100 行) |
| 19 | 咖啡自动机 | ✅ `19_coffee_automaton.ipynb` | 不可逆性、熵、时间之箭、Landauer 原理 |
| 20 | **神经图灵机** | ✅ `20_neural_turing_machine.ipynb` | 外部存储器、可微分寻址 |
| 21 | Deep Speech 2 (CTC) | ✅ `21_ctc_speech.ipynb` | CTC 损失、语音识别 |
| 22 | **缩放定律** | ✅ `22_scaling_laws.ipynb` | 幂律、计算最优训练 |

### 理论与元学习(论文 23-30)

| # | 论文 | Notebook | 关键概念 |
|---|-------|----------|--------------|
| 23 | MDL 原理 | ✅ `23_mdl_principle.ipynb` | 信息论、模型选择、压缩 |
| 24 | **机器超级智能** | ✅ `24_machine_super_intelligence.ipynb` | 通用 AI、AIXI、Solomonoff 归纳、智能度量、自我改进 |
| 25 | Kolmogorov 复杂性 | ✅ `25_kolmogorov_complexity.ipynb` | 压缩、算法随机性、通用先验 |
| 26 | **CS231n:用于视觉识别的 CNN** | ✅ `26_cs231n_cnn_fundamentals.ipynb` | 图像分类流程、kNN/线性/NN/CNN、反向传播、优化、照料神经网络 |
| 27 | 多标记预测 | ✅ `27_multi_token_prediction.ipynb` | 多个未来标记、样本效率、快 2-3 倍 |
| 28 | 密集段落检索 | ✅ `28_dense_passage_retrieval.ipynb` | 双编码器、MIPS、批内负样本 |
| 29 | 检索增强生成 | ✅ `29_rag.ipynb` | RAG-Sequence、RAG-Token、知识检索 |
| 30 | Lost in the Middle | ✅ `30_lost_in_middle.ipynb` | 位置偏差、长上下文、U 形曲线 |

## 精选实现

### 🌟 必读 Notebooks

这些实现涵盖了最具影响力的论文,并展示了核心深度学习概念:

#### 基础
1. **`02_char_rnn_karpathy.ipynb`** - 字符级 RNN
   - 从零构建 RNN
   - 理解通过时间的反向传播
   - 生成文本

2. **`03_lstm_understanding.ipynb`** - LSTM 网络
   - 实现遗忘/输入/输出门
   - 可视化门激活
   - 与普通 RNN 比较

3. **`04_rnn_regularization.ipynb`** - RNN 正则化
   - RNN 的变分 dropout
   - 正确的 dropout 放置
   - 训练改进

4. **`05_neural_network_pruning.ipynb`** - 网络剪枝与 MDL
   - 基于幅度的剪枝
   - 迭代剪枝与微调
   - 90%+ 稀疏性且损失最小
   - 最小描述长度原理

#### 计算机视觉
5. **`07_alexnet_cnn.ipynb`** - CNN 与 AlexNet
   - 从零实现卷积层
   - 最大池化和 ReLU
   - 数据增强技术

6. **`10_resnet_deep_residual.ipynb`** - ResNet
   - 跳跃连接解决退化问题
   - 梯度流可视化
   - 恒等映射直觉

7. **`15_identity_mappings_resnet.ipynb`** - 预激活 ResNet
   - 预激活 vs 后激活
   - 更好的梯度流
   - 训练 1000+ 层网络

8. **`11_dilated_convolutions.ipynb`** - 扩张卷积
   - 多尺度感受野
   - 无需池化
   - 语义分割

#### 注意力机制与 Transformer
9. **`14_bahdanau_attention.ipynb`** - 神经机器翻译
   - 原始注意力机制
   - 带对齐的 Seq2seq
   - 注意力可视化

10. **`13_attention_is_all_you_need.ipynb`** - Transformer
    - 缩放点积注意力
    - 多头注意力
    - 位置编码
    - 现代 LLM 的基础

11. **`06_pointer_networks.ipynb`** - 指针网络
    - 注意力作为选择
    - 组合优化
    - 可变输出大小

12. **`08_seq2seq_for_sets.ipynb`** - 用于集合的 Seq2Seq
    - 排列不变集编码器
    - 读-处理-写架构
    - 无序元素的注意力
    - 排序和集合操作
    - 比较:顺序敏感 vs 顺序不变

13. **`09_gpipe.ipynb`** - GPipe 流水线并行
    - 跨设备的模型分区
    - 流水线利用的微批处理
    - F-then-B 调度(全部前向,全部反向)
    - 重计算(梯度检查点)
    - 气泡时间分析
    - 训练大于单设备内存的模型

#### Advanced Topics
14. **`12_graph_neural_networks.ipynb`** - Graph Neural Networks
    - Message passing framework
    - Graph convolutions
    - Molecular property prediction

15. **`16_relational_reasoning.ipynb`** - Relation Networks
    - Pairwise relational reasoning
    - Visual QA
    - Permutation invariance

16. **`18_relational_rnn.ipynb`** - Relational RNN
    - LSTM with relational memory
    - Multi-head self-attention across memory slots
    - Architecture demonstration (forward pass)
    - Sequential reasoning tasks
    - **Section 11: Manual backpropagation implementation (~1100 lines)**
    - Complete gradient computation for all components
    - Gradient checking with numerical verification

17. **`20_neural_turing_machine.ipynb`** - Memory-Augmented Networks
    - Content & location addressing
    - Differentiable read/write
    - External memory

18. **`21_ctc_speech.ipynb`** - CTC Loss & Speech Recognition
    - Connectionist Temporal Classification
    - Alignment-free training
    - Forward algorithm

#### Generative Models
19. **`17_variational_autoencoder.ipynb`** - VAE
    - Generative modeling
    - ELBO loss
    - Latent space visualization

#### Modern Applications
20. **`27_multi_token_prediction.ipynb`** - Multi-Token Prediction
    - Predict multiple future tokens
    - 2-3x sample efficiency
    - Speculative decoding
    - Faster training & inference

21. **`28_dense_passage_retrieval.ipynb`** - Dense Retrieval
    - Dual encoder architecture
    - In-batch negatives
    - Semantic search

22. **`29_rag.ipynb`** - Retrieval-Augmented Generation
    - RAG-Sequence vs RAG-Token
    - Combining retrieval + generation
    - Knowledge-grounded outputs

23. **`30_lost_in_middle.ipynb`** - Long Context Analysis
    - Position bias in LLMs
    - U-shaped performance curve
    - Document ordering strategies

#### Scaling & Theory
24. **`22_scaling_laws.ipynb`** - Scaling Laws
    - Power law relationships
    - Compute-optimal training
    - Performance prediction

25. **`23_mdl_principle.ipynb`** - Minimum Description Length
    - Information-theoretic model selection
    - Compression = Understanding
    - MDL vs AIC/BIC comparison
    - Neural network architecture selection
    - MDL-based pruning (connects to Paper 5)
    - Kolmogorov complexity preview

26. **`25_kolmogorov_complexity.ipynb`** - Kolmogorov Complexity
    - K(x) = shortest program generating x
    - Randomness = Incompressibility
    - Algorithmic probability (Solomonoff)
    - Universal prior for induction
    - Connection to Shannon entropy
    - Occam's Razor formalized
    - Theoretical foundation for ML

27. **`24_machine_super_intelligence.ipynb`** - Universal Artificial Intelligence
    - **Formal theory of intelligence (Legg & Hutter)**
    - Psychometric g-factor and universal intelligence Υ(π)
    - Solomonoff induction for sequence prediction
    - AIXI: Theoretically optimal RL agent
    - Monte Carlo AIXI (MC-AIXI) approximation
    - Kolmogorov complexity estimation
    - Intelligence measurement across environments
    - Recursive self-improvement dynamics
    - Intelligence explosion scenarios
    - **6 sections: from psychometrics to superintelligence**
    - Connects Papers #23 (MDL), #25 (Kolmogorov), #8 (DQN)

28. **`01_complexity_dynamics.ipynb`** - Complexity & Entropy
    - Cellular automata (Rule 30)
    - Entropy growth
    - Irreversibility (basic introduction)

28. **`19_coffee_automaton.ipynb`** - The Coffee Automaton (Deep Dive)
    - **Comprehensive exploration of irreversibility**
    - Coffee mixing and diffusion processes
    - Entropy growth and coarse-graining
    - Phase space and Liouville's theorem
    - Poincaré recurrence theorem (will unmix after e^N time!)
    - Maxwell's demon and Landauer's principle
    - Computational irreversibility (one-way functions, hashing)
    - Information bottleneck in machine learning
    - Biological irreversibility (life and the 2nd law)
    - Arrow of time: fundamental vs emergent
    - **10 comprehensive sections exploring irreversibility across all scales**

29. **`26_cs231n_cnn_fundamentals.ipynb`** - CS231n: Vision from First Principles
    - **Complete vision pipeline in pure NumPy**
    - k-Nearest Neighbors baseline
    - Linear classifiers (SVM and Softmax)
    - Optimization (SGD, Momentum, Adam, learning rate schedules)
    - 2-layer neural networks with backpropagation
    - Convolutional layers (conv, pool, ReLU)
    - Complete CNN architecture (Mini-AlexNet)
    - Visualization techniques (filters, saliency maps)
    - Transfer learning principles
    - Babysitting tips (sanity checks, hyperparameter tuning, monitoring)
    - **10 sections covering entire CS231n curriculum**
    - Ties together Papers #7 (AlexNet), #10 (ResNet), #11 (Dilated Conv)

## Repository Structure

```
sutskever-30-implementations/
├── README.md                           # This file
├── PROGRESS.md                         # Implementation progress tracking
├── IMPLEMENTATION_TRACKS.md            # Detailed tracks for all 30 papers
│
├── 01_complexity_dynamics.ipynb        # Entropy & complexity
├── 02_char_rnn_karpathy.ipynb         # Vanilla RNN
├── 03_lstm_understanding.ipynb         # LSTM gates
├── 04_rnn_regularization.ipynb         # Dropout for RNNs
├── 05_neural_network_pruning.ipynb     # Pruning & MDL
├── 06_pointer_networks.ipynb           # Attention pointers
├── 07_alexnet_cnn.ipynb               # CNNs & AlexNet
├── 08_seq2seq_for_sets.ipynb          # Permutation-invariant sets
├── 09_gpipe.ipynb                     # Pipeline parallelism
├── 10_resnet_deep_residual.ipynb      # Residual connections
├── 11_dilated_convolutions.ipynb       # Multi-scale convolutions
├── 12_graph_neural_networks.ipynb      # Message passing GNNs
├── 13_attention_is_all_you_need.ipynb # Transformer architecture
├── 14_bahdanau_attention.ipynb         # Original attention
├── 15_identity_mappings_resnet.ipynb   # Pre-activation ResNet
├── 16_relational_reasoning.ipynb       # Relation networks
├── 17_variational_autoencoder.ipynb   # VAE
├── 18_relational_rnn.ipynb             # Relational RNN
├── 19_coffee_automaton.ipynb           # Irreversibility deep dive
├── 20_neural_turing_machine.ipynb     # External memory
├── 21_ctc_speech.ipynb                # CTC loss
├── 22_scaling_laws.ipynb              # Empirical scaling
├── 23_mdl_principle.ipynb             # MDL & compression
├── 24_machine_super_intelligence.ipynb # Universal AI & AIXI
├── 25_kolmogorov_complexity.ipynb     # K(x) & randomness
├── 26_cs231n_cnn_fundamentals.ipynb    # Vision from first principles
├── 27_multi_token_prediction.ipynb     # Multi-token prediction
├── 28_dense_passage_retrieval.ipynb    # Dense retrieval
├── 29_rag.ipynb                       # RAG architecture
└── 30_lost_in_middle.ipynb            # Long context analysis
```

**All 30 papers implemented! (100% complete!) 🎉**

## Learning Path

### Beginner Track (Start here!)
1. **Character RNN** (`02_char_rnn_karpathy.ipynb`) - Learn basic RNNs
2. **LSTM** (`03_lstm_understanding.ipynb`) - Understand gating mechanisms
3. **CNNs** (`07_alexnet_cnn.ipynb`) - Computer vision fundamentals
4. **ResNet** (`10_resnet_deep_residual.ipynb`) - Skip connections
5. **VAE** (`17_variational_autoencoder.ipynb`) - Generative models

### Intermediate Track
6. **RNN Regularization** (`04_rnn_regularization.ipynb`) - Better training
7. **Bahdanau Attention** (`14_bahdanau_attention.ipynb`) - Attention basics
8. **Pointer Networks** (`06_pointer_networks.ipynb`) - Attention as selection
9. **Seq2Seq for Sets** (`08_seq2seq_for_sets.ipynb`) - Permutation invariance
10. **CS231n** (`26_cs231n_cnn_fundamentals.ipynb`) - Complete vision pipeline (kNN → CNNs)
11. **GPipe** (`09_gpipe.ipynb`) - Pipeline parallelism for large models
12. **Transformers** (`13_attention_is_all_you_need.ipynb`) - Modern architecture
13. **Dilated Convolutions** (`11_dilated_convolutions.ipynb`) - Receptive fields
14. **Scaling Laws** (`22_scaling_laws.ipynb`) - Understanding scale

### Advanced Track
15. **Pre-activation ResNet** (`15_identity_mappings_resnet.ipynb`) - Architecture details
16. **Graph Neural Networks** (`12_graph_neural_networks.ipynb`) - Graph learning
17. **Relation Networks** (`16_relational_reasoning.ipynb`) - Relational reasoning
18. **Neural Turing Machines** (`20_neural_turing_machine.ipynb`) - External memory
19. **CTC Loss** (`21_ctc_speech.ipynb`) - Speech recognition
20. **Dense Retrieval** (`28_dense_passage_retrieval.ipynb`) - Semantic search
21. **RAG** (`29_rag.ipynb`) - Retrieval-augmented generation
22. **Lost in the Middle** (`30_lost_in_middle.ipynb`) - Long context analysis

### Theory & Fundamentals
23. **MDL Principle** (`23_mdl_principle.ipynb`) - Model selection via compression
24. **Kolmogorov Complexity** (`25_kolmogorov_complexity.ipynb`) - Randomness & information
25. **Complexity Dynamics** (`01_complexity_dynamics.ipynb`) - Entropy & emergence
26. **Coffee Automaton** (`19_coffee_automaton.ipynb`) - Deep dive into irreversibility

## Key Insights from the Sutskever 30

### Architecture Evolution
- **RNN → LSTM**: Gating solves vanishing gradients
- **Plain Networks → ResNet**: Skip connections enable depth
- **RNN → Transformer**: Attention enables parallelization
- **Fixed vocab → Pointers**: Output can reference input

### Fundamental Mechanisms
- **Attention**: Differentiable selection mechanism
- **Residual Connections**: Gradient highways
- **Gating**: Learned information flow control
- **External Memory**: Separate storage from computation

### Training Insights
- **Scaling Laws**: Performance predictably improves with scale
- **Regularization**: Dropout, weight decay, data augmentation
- **Optimization**: Gradient clipping, learning rate schedules
- **Compute-Optimal**: Balance model size and training data

### Theoretical Foundations
- **Information Theory**: Compression, entropy, MDL
- **Complexity**: Kolmogorov complexity, power laws
- **Generative Modeling**: VAE, ELBO, latent spaces
- **Memory**: Differentiable data structures

## 实现理念

### 为什么只用 NumPy?

这些实现有意避免使用 PyTorch/TensorFlow,以:
- **加深理解**: 看看框架抽象了什么
- **教育清晰度**: 没有魔法,每个操作都是显式的
- **核心概念**: 关注算法,而不是框架 API
- **可迁移的知识**: 原则适用于任何框架

### 合成数据方法

每个 notebook 生成自己的数据,以:
- **立即执行**: 无需下载数据集
- **受控实验**: 理解简单情况下的行为
- **概念专注**: 数据不会掩盖算法
- **快速迭代**: 立即修改和重新运行

## 扩展与后续步骤

### 在这些实现基础上构建

理解核心概念后,尝试:

1. **扩大规模**: 在 PyTorch/JAX 中为真实数据集实现
2. **组合技术**: 例如,ResNet + Attention
3. **现代变体**:
   - RNN → GRU → Transformer
   - VAE → β-VAE → VQ-VAE
   - ResNet → ResNeXt → EfficientNet
4. **应用**: 应用于实际问题

### 研究方向

Sutskever 30 指向:
- 扩展(更大的模型、更多数据)
- 效率(稀疏模型、量化)
- 能力(推理、多模态)
- 理解(可解释性、理论)

## 资源

### 原始论文
完整引用和链接请参阅 `IMPLEMENTATION_TRACKS.md`

### 延伸阅读
- [Ilya Sutskever 的阅读清单 (GitHub)](https://github.com/dzyim/ilya-sutskever-recommended-reading)
- [Aman 的 AI 日志 - Sutskever 30 入门](https://aman.ai/primers/ai/top-30-papers/)
- [带注释的 Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)
- [Andrej Karpathy 的博客](http://karpathy.github.io/)

### 课程
- Stanford CS231n: 卷积神经网络
- Stanford CS224n: 深度学习自然语言处理
- MIT 6.S191: 深度学习导论

## 贡献

这些实现是教育性的,可以改进!考虑:
- 添加更多可视化
- 实现缺失的论文
- 改进说明
- 发现错误
- 添加与框架实现的比较

## 引用

如果你在工作中或教学中使用这些实现:

```bibtex
@misc{sutskever30implementations,
  title={Sutskever 30: 完整实现套件},
  author={Paul "The Pageman" Pajo, pageman@gmail.com},
  year={2025},
  note={Ilya Sutskever 推荐阅读清单的教育实现,灵感来自 https://papercode.vercel.app/}
}
```

## 许可证

教育用途。原始研究引用请参阅各篇论文。

## 致谢

- **Ilya Sutskever**: 策划了这个必读清单
- **论文作者**: 他们的基础贡献
- **社区**: 让这些想法变得易于理解

---

## 最新添加内容 (2025 年 12 月)

### 最近实现(21 篇新论文!)
- ✅ **论文 4**: RNN 正则化(变分 dropout)
- ✅ **论文 5**: 神经网络剪枝(MDL,90%+ 稀疏性)
- ✅ **论文 7**: AlexNet(从零开始的 CNN)
- ✅ **论文 8**: 用于集合的 Seq2Seq(排列不变性、注意力池化)
- ✅ **论文 9**: GPipe(流水线并行、微批处理、重计算)
- ✅ **论文 19**: 咖啡自动机(深入探讨不可逆性、熵、Landauer 原理)
- ✅ **论文 26**: CS231n(完整视觉流程:kNN → CNN,全部使用 NumPy)
- ✅ **论文 11**: 扩张卷积(多尺度)
- ✅ **论文 12**: 图神经网络(消息传递)
- ✅ **论文 14**: Bahdanau 注意力(原始注意力)
- ✅ **论文 15**: ResNet 恒等映射(预激活)
- ✅ **论文 16**: 关系推理(关系网络)
- ✅ **论文 18**: 关系 RNN(关系记忆 + 第 11 节:手动反向传播~1100 行)
- ✅ **论文 21**: Deep Speech 2(CTC 损失)
- ✅ **论文 23**: MDL 原理(压缩、模型选择、连接论文 5 & 25)
- ✅ **论文 24**: 机器超级智能(通用 AI、AIXI、Solomonoff 归纳、智能度量、递归自我改进)
- ✅ **论文 25**: Kolmogorov 复杂性(随机性、算法概率、理论基础)
- ✅ **论文 27**: 多标记预测(2-3 倍样本效率)
- ✅ **论文 28**: 密集段落检索(双编码器)
- ✅ **论文 29**: RAG(检索增强生成)
- ✅ **论文 30**: Lost in the Middle(长上下文)

## 快速参考:实现复杂度

### 一个下午可以实现的
- ✅ 字符级 RNN
- ✅ LSTM
- ✅ ResNet
- ✅ 简单 VAE
- ✅ 扩张卷积

### 周末项目
- ✅ Transformer
- ✅ 指针网络
- ✅ 图神经网络
- ✅ 关系网络
- ✅ 神经图灵机
- ✅ CTC 损失
- ✅ 密集检索

### 一周深度研究
- ✅ 完整 RAG 系统
- ⚠️ 大规模实验
- ⚠️ 超参数优化

---

**"如果你真的学会了所有这些,你就会知道今天 90% 的重要内容。"** - Ilya Sutskever

学习愉快! 🚀
