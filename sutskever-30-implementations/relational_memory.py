"""
Relational Memory Core Module (关系记忆核心模块)
论文 18: Relational RNN - 实现任务 P2-T1

此模块实现了 Relational RNN 论文的核心创新：
一组通过多头自注意力 (multi-head self-attention) 相互交互的记忆槽 (memory slots)，
从而实现跨存储信息的关系推理。

关系记忆核心维护一组可以相互关注的记忆向量（槽），
允许信息共享和关系推理。这是与使用单个隐藏状态向量的传统 RNN 的关键区别。

Sutskever 30 篇论文项目的教育性实现。
"""

import numpy as np
from attention_mechanism import multi_head_attention, init_attention_params


def layer_norm(x, gamma=None, beta=None, eps=1e-6):
    """
    层归一化 (Layer Normalization)。

    对每个样本在特征维度上进行独立的归一化。
    这有助于稳定训练，并允许每层将其输入调整为零均值和单位方差。

    Args:
        x: 输入张量，形状 (..., d_model)
        gamma: 缩放参数，形状 (d_model,)
        beta: 平移参数，形状 (d_model,)
        eps: 用于数值稳定性的小常数

    Returns:
        归一化后的输出，形状 (..., d_model)

    数学公式:
        mean = mean(x, axis=-1, keepdims=True)
        var = var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / sqrt(var + eps)
        output = gamma * x_norm + beta
    """
    # 计算最后一个维度（特征维度）的均值和方差
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)

    # 归一化
    x_norm = (x - mean) / np.sqrt(var + eps)

    # 如果提供了参数，则进行缩放和平移
    if gamma is not None and beta is not None:
        # 确保 gamma 和 beta 具有正确的形状以便进行广播
        assert gamma.shape[-1] == x.shape[-1], \
            f"gamma shape {gamma.shape} incompatible with x shape {x.shape}"
        assert beta.shape[-1] == x.shape[-1], \
            f"beta shape {beta.shape} incompatible with x shape {x.shape}"

        x_norm = gamma * x_norm + beta

    return x_norm


def gated_update(old_value, new_value, gate_weights=None):
    """
    记忆的门控更新机制。

    使用学习到的门在旧记忆值和新记忆值之间进行插值。
    这允许模型学习何时保留旧信息与何时融合新信息。

    Args:
        old_value: 旧记忆，形状 (..., d_model)
        new_value: 候选新记忆，形状 (..., d_model)
        gate_weights: 可选的门控参数，形状 (d_model * 2, d_model)
                     如果为 None，则直接返回 new_value

    Returns:
        更新后的记忆，形状 (..., d_model)

    数学公式:
        gate_input = concat([old_value, new_value], axis=-1)
        gate = sigmoid(gate_input @ gate_weights)
        output = gate * new_value + (1 - gate) * old_value
    """
    if gate_weights is None:
        # 无门控，直接返回新值
        return new_value

    assert old_value.shape == new_value.shape, \
        f"Shape mismatch: old_value {old_value.shape} vs new_value {new_value.shape}"

    d_model = old_value.shape[-1]

    # 拼接旧值和新值
    gate_input = np.concatenate([old_value, new_value], axis=-1)
    # gate_input: (..., d_model * 2)

    # 使用 sigmoid 计算门控值
    # gate_weights: (d_model * 2, d_model)
    gate_logits = np.matmul(gate_input, gate_weights)  # (..., d_model)
    gate = 1.0 / (1.0 + np.exp(-gate_logits))  # sigmoid

    # 门控组合
    output = gate * new_value + (1.0 - gate) * old_value

    return output


def init_memory(batch_size, num_slots, slot_size, init_std=0.1):
    """
    初始化记忆槽。

    为关系记忆核心创建初始记忆状态。
    使用小的随机值初始化记忆以打破对称性。

    Args:
        batch_size: 批次中的样本数
        num_slots: 记忆槽的数量
        slot_size: 每个记忆槽的维度
        init_std: 初始化的标准差

    Returns:
        memory: 形状 (batch_size, num_slots, slot_size)
    """
    memory = np.random.randn(batch_size, num_slots, slot_size) * init_std
    return memory


class RelationalMemory:
    """
    使用多头自注意力的关系记忆核心 (Relational Memory Core)。

    这是 Relational RNN 论文的核心创新。
    Relational Memory 不是维护单个隐藏状态向量（像传统 RNN 那样），
    而是维护多个可以通过自注意力相互交互的记忆槽。这允许模型：

    1. 同时存储多条信息
    2. 通过允许槽相互关注来实现关系推理
    3. 基于相关性在槽之间动态路由信息

    架构:
        1. 跨记忆槽的多头自注意力
        2. 注意力周围的残差连接
        3. 用于稳定性的层归一化
        4. 可选的门控更新以控制信息流
        5. 可选的通过注意力进行的输入融合

    记忆作为一个关系推理模块，可以维护和操作结构化表示。
    """

    def __init__(self, num_slots=8, slot_size=64, num_heads=4,
                 use_gate=True, use_input_attention=True):
        """
        初始化关系记忆核心。

        Args:
            num_slots: 记忆槽的数量 (默认: 8)
            slot_size: 每个记忆槽的维度 (默认: 64)
            num_heads: 注意力头的数量 (默认: 4)
            use_gate: 是否使用门控更新 (默认: True)
            use_input_attention: 是否通过注意力融合输入 (默认: True)
        """
        self.num_slots = num_slots
        self.slot_size = slot_size
        self.num_heads = num_heads
        self.use_gate = use_gate
        self.use_input_attention = use_input_attention

        # 检查 slot_size 是否可被 num_heads 整除
        assert slot_size % num_heads == 0, \
            f"slot_size ({slot_size}) must be divisible by num_heads ({num_heads})"

        # 初始化自注意力的注意力参数
        self.attn_params = init_attention_params(slot_size, num_heads)

        # 初始化层归一化参数
        self.ln1_gamma = np.ones(slot_size)
        self.ln1_beta = np.zeros(slot_size)
        self.ln2_gamma = np.ones(slot_size)
        self.ln2_beta = np.zeros(slot_size)

        # 如果使用门控，初始化门控参数
        if use_gate:
            # 门控接受拼接的 [old, new] 并输出门控值
            std = np.sqrt(2.0 / (slot_size * 2 + slot_size))
            self.gate_weights = np.random.randn(slot_size * 2, slot_size) * std
        else:
            self.gate_weights = None

        # 如果使用输入融合，初始化相关参数
        if use_input_attention:
            self.ln_input_gamma = np.ones(slot_size)
            self.ln_input_beta = np.zeros(slot_size)

    def forward(self, memory, input_vec=None):
        """
        关系记忆核心的前向传播。

        Args:
            memory: 当前记忆状态，形状 (batch, num_slots, slot_size)
            input_vec: 可选的要融合的输入，形状 (batch, input_size)
                      如果提供且 use_input_attention=True，则会对输入进行关注

        Returns:
            updated_memory: 新的记忆状态，形状 (batch, num_slots, slot_size)
            attention_weights: 自注意力权重，形状 (batch, num_heads, num_slots, num_slots)

        算法:
            1. 跨记忆槽的自注意力
            2. 添加残差连接
            3. 层归一化
            4. 可选：关注输入
            5. 可选：门控更新
        """
        # 验证输入形状
        assert memory.ndim == 3, \
            f"memory must be 3D (batch, num_slots, slot_size), got {memory.shape}"
        batch_size, num_slots, slot_size = memory.shape
        assert num_slots == self.num_slots, \
            f"Expected {self.num_slots} slots, got {num_slots}"
        assert slot_size == self.slot_size, \
            f"Expected slot_size {self.slot_size}, got {slot_size}"

        # 存储原始记忆用于残差和门控
        memory_orig = memory

        # 步骤 1: 跨记忆槽的多头自注意力
        # 记忆关注自身：Q=K=V=memory
        attn_output, attn_weights = multi_head_attention(
            Q=memory,
            K=memory,
            V=memory,
            num_heads=self.num_heads,
            W_q=self.attn_params['W_q'],
            W_k=self.attn_params['W_k'],
            W_v=self.attn_params['W_v'],
            W_o=self.attn_params['W_o'],
            mask=None
        )
        # attn_output: (batch, num_slots, slot_size)
        # attn_weights: (batch, num_heads, num_slots, num_slots)

        # 步骤 2: 残差连接
        memory = memory_orig + attn_output

        # 步骤 3: 层归一化
        memory = layer_norm(
            memory,
            gamma=self.ln1_gamma,
            beta=self.ln1_beta
        )

        # 步骤 4: 可选的输入注意力
        # 如果提供了输入且我们使用输入注意力，
        # 通过广播和门控将输入融合到记忆中
        if input_vec is not None and self.use_input_attention:
            # Input_vec: (batch, input_size)
            # 需要使其与记忆兼容

            # 如果需要，将输入投影到 slot_size
            if input_vec.shape[-1] != self.slot_size:
                # 简单的线性投影
                input_size = input_vec.shape[-1]
                if not hasattr(self, 'input_projection'):
                    # 初始化投影矩阵
                    std = np.sqrt(2.0 / (input_size + self.slot_size))
                    self.input_projection = np.random.randn(input_size, self.slot_size) * std

                # 投影输入
                input_vec_proj = np.matmul(input_vec, self.input_projection)
            else:
                input_vec_proj = input_vec

            # 将输入广播到所有记忆槽: (batch, num_slots, slot_size)
            # 每个槽都能看到相同的输入
            input_broadcast = np.tile(input_vec_proj[:, np.newaxis, :], (1, self.num_slots, 1))

            # 通过简单的门控机制组合记忆和输入
            # 这与完整的交叉注意力相比是一种简化的方法，
            # 后者需要处理不同的序列长度

            # 拼接记忆和输入，然后投影
            memory_input_concat = np.concatenate([memory, input_broadcast], axis=-1)
            # Shape: (batch, num_slots, slot_size * 2)

            # 投影回 slot_size
            if not hasattr(self, 'input_combine_weights'):
                std = np.sqrt(2.0 / (self.slot_size * 2 + self.slot_size))
                self.input_combine_weights = np.random.randn(self.slot_size * 2, self.slot_size) * std

            input_contribution = np.matmul(memory_input_concat, self.input_combine_weights)
            # Shape: (batch, num_slots, slot_size)

            # 添加残差并归一化
            memory_before_input = memory
            memory = memory_before_input + input_contribution
            memory = layer_norm(
                memory,
                gamma=self.ln_input_gamma,
                beta=self.ln_input_beta
            )

        # 步骤 5: 可选的门控更新
        if self.use_gate and self.gate_weights is not None:
            memory = gated_update(
                old_value=memory_orig,
                new_value=memory,
                gate_weights=self.gate_weights
            )

        return memory, attn_weights

    def reset_memory(self, batch_size, init_std=0.1):
        """
        创建新的记忆状态。

        Args:
            batch_size: 批次中的样本数
            init_std: 初始化的标准差

        Returns:
            memory: 形状 (batch_size, num_slots, slot_size)
        """
        return init_memory(batch_size, self.num_slots, self.slot_size, init_std)


# ============================================================================
# 测试函数 (Test Functions)
# ============================================================================

def test_layer_norm():
    """测试层归一化 (Test layer normalization)。"""
    print("=" * 80)
    print("Testing Layer Normalization (测试层归一化)")
    print("=" * 80)

    np.random.seed(42)

    # 测试基本层归一化
    batch_size = 2
    seq_len = 5
    d_model = 8

    x = np.random.randn(batch_size, seq_len, d_model) * 2.0 + 3.0

    print(f"\nInput shape: {x.shape}")
    print(f"Input mean (approx): {np.mean(x):.4f}")
    print(f"Input std (approx): {np.std(x):.4f}")

    # 测试无 gamma/beta
    print("\n[Test 1] Layer norm without scale/shift")
    x_norm = layer_norm(x)

    # 检查每个样本是否已被归一化
    for b in range(batch_size):
        for s in range(seq_len):
            vec_mean = np.mean(x_norm[b, s])
            vec_std = np.std(x_norm[b, s])
            assert np.abs(vec_mean) < 1e-6, f"Mean not close to 0: {vec_mean}"
            assert np.abs(vec_std - 1.0) < 1e-6, f"Std not close to 1: {vec_std}"

    print(f"  Output mean (approx): {np.mean(x_norm):.6f}")
    print(f"  Output std (approx): {np.std(x_norm):.4f}")
    print(f"  Each vector normalized: PASS")

    # 测试带 gamma/beta
    print("\n[Test 2] Layer norm with scale/shift")
    gamma = np.ones(d_model) * 2.0
    beta = np.ones(d_model) * 0.5

    x_norm_scaled = layer_norm(x, gamma=gamma, beta=beta)

    # 检查是否应用了缩放
    # 每个归一化的向量应该被缩放和平移
    for b in range(batch_size):
        for s in range(seq_len):
            vec_mean = np.mean(x_norm_scaled[b, s])
            # 均值应该接近 mean(beta) = 0.5
            assert np.abs(vec_mean - 0.5) < 0.1, f"Mean not close to 0.5: {vec_mean}"

    print(f"  Output mean (approx): {np.mean(x_norm_scaled):.4f}")
    print(f"  Scaling applied: PASS")

    print("\n" + "=" * 80)
    print("Layer Normalization: ALL TESTS PASSED")
    print("=" * 80 + "\n")


def test_gated_update():
    """测试门控更新机制 (Test gated update mechanism)。"""
    print("=" * 80)
    print("Testing Gated Update (测试门控更新)")
    print("=" * 80)

    np.random.seed(42)

    batch_size = 2
    num_slots = 4
    d_model = 8

    old_value = np.random.randn(batch_size, num_slots, d_model)
    new_value = np.random.randn(batch_size, num_slots, d_model)

    print(f"\nOld value shape: {old_value.shape}")
    print(f"New value shape: {new_value.shape}")

    # 测试无门控 (应返回 new_value)
    print("\n[Test 1] Update without gate")
    result = gated_update(old_value, new_value, gate_weights=None)
    assert np.allclose(result, new_value), "Without gate should return new_value"
    print(f"  Returns new_value: PASS")

    # 测试带门控
    print("\n[Test 2] Update with gate")
    std = np.sqrt(2.0 / (d_model * 2 + d_model))
    gate_weights = np.random.randn(d_model * 2, d_model) * std

    result_gated = gated_update(old_value, new_value, gate_weights=gate_weights)

    print(f"  Output shape: {result_gated.shape}")
    assert result_gated.shape == old_value.shape, "Output shape mismatch"
    print(f"  Output shape correct: PASS")

    # 检查输出是旧值和新值的组合
    # 通常它应该不同于 old_value 和 new_value
    # 除非门控全为 0 或全为 1
    assert not np.allclose(result_gated, old_value), "Output should differ from old_value"
    assert not np.allclose(result_gated, new_value), "Output should differ from new_value"
    print(f"  Output is combination of old and new: PASS")

    # 检查数值稳定性
    assert not np.any(np.isnan(result_gated)), "Output contains NaN"
    assert not np.any(np.isinf(result_gated)), "Output contains Inf"
    print(f"  No NaN/Inf in output: PASS")

    print("\n" + "=" * 80)
    print("Gated Update: ALL TESTS PASSED")
    print("=" * 80 + "\n")


def test_init_memory():
    """测试记忆初始化 (Test memory initialization)。"""
    print("=" * 80)
    print("Testing Memory Initialization (测试记忆初始化)")
    print("=" * 80)

    np.random.seed(42)

    batch_size = 2
    num_slots = 4
    slot_size = 64

    print(f"\nParameters:")
    print(f"  batch_size: {batch_size}")
    print(f"  num_slots: {num_slots}")
    print(f"  slot_size: {slot_size}")

    memory = init_memory(batch_size, num_slots, slot_size)

    print(f"\nMemory shape: {memory.shape}")
    assert memory.shape == (batch_size, num_slots, slot_size), \
        f"Shape mismatch: expected {(batch_size, num_slots, slot_size)}, got {memory.shape}"
    print(f"  Shape correct: PASS")

    # 检查初始化统计数据
    print(f"\nMemory statistics:")
    print(f"  Mean: {np.mean(memory):.6f}")
    print(f"  Std: {np.std(memory):.4f}")

    # 应该大致为零均值，小标准差
    assert np.abs(np.mean(memory)) < 0.1, "Mean too far from 0"
    assert 0.05 < np.std(memory) < 0.2, "Std outside expected range"
    print(f"  Statistics reasonable: PASS")

    print("\n" + "=" * 80)
    print("Memory Initialization: ALL TESTS PASSED")
    print("=" * 80 + "\n")


def test_relational_memory():
    """测试 RelationalMemory 类 (Test the RelationalMemory class)。"""
    print("=" * 80)
    print("Testing Relational Memory Core (测试关系记忆核心)")
    print("=" * 80)

    np.random.seed(42)

    # 测试参数 (如任务中指定)
    batch_size = 2
    num_slots = 4
    slot_size = 64
    num_heads = 2

    print(f"\nParameters:")
    print(f"  batch_size: {batch_size}")
    print(f"  num_slots: {num_slots}")
    print(f"  slot_size: {slot_size}")
    print(f"  num_heads: {num_heads}")

    # 初始化关系记忆
    print("\n[Test 1] Initialization")
    rm = RelationalMemory(
        num_slots=num_slots,
        slot_size=slot_size,
        num_heads=num_heads,
        use_gate=True,
        use_input_attention=True
    )

    print(f"  RelationalMemory created")
    print(f"  num_slots: {rm.num_slots}")
    print(f"  slot_size: {rm.slot_size}")
    print(f"  num_heads: {rm.num_heads}")
    print(f"  use_gate: {rm.use_gate}")
    print(f"  use_input_attention: {rm.use_input_attention}")

    # 验证参数已初始化
    assert rm.attn_params is not None, "Attention params not initialized"
    assert rm.gate_weights is not None, "Gate weights not initialized"
    print(f"  All parameters initialized: PASS")

    # 测试记忆重置
    print("\n[Test 2] Memory reset")
    memory = rm.reset_memory(batch_size)
    print(f"  Memory shape: {memory.shape}")
    assert memory.shape == (batch_size, num_slots, slot_size), \
        f"Memory shape mismatch: expected {(batch_size, num_slots, slot_size)}, got {memory.shape}"
    print(f"  Memory shape correct: PASS")

    # 测试无输入的前向传播
    print("\n[Test 3] Forward pass without input")
    updated_memory, attn_weights = rm.forward(memory)

    print(f"  Updated memory shape: {updated_memory.shape}")
    print(f"  Attention weights shape: {attn_weights.shape}")

    assert updated_memory.shape == (batch_size, num_slots, slot_size), \
        f"Updated memory shape mismatch"
    assert attn_weights.shape == (batch_size, num_heads, num_slots, num_slots), \
        f"Attention weights shape mismatch"
    print(f"  Output shapes correct: PASS")

    # 检查注意力权重和为 1
    attn_sums = np.sum(attn_weights, axis=-1)
    assert np.allclose(attn_sums, 1.0), "Attention weights don't sum to 1"
    print(f"  Attention weights sum to 1: PASS")

    # 检查 NaN/Inf
    assert not np.any(np.isnan(updated_memory)), "Memory contains NaN"
    assert not np.any(np.isinf(updated_memory)), "Memory contains Inf"
    assert not np.any(np.isnan(attn_weights)), "Attention weights contain NaN"
    assert not np.any(np.isinf(attn_weights)), "Attention weights contain Inf"
    print(f"  No NaN/Inf in outputs: PASS")

    # 测试带输入的前向传播
    print("\n[Test 4] Forward pass with input")
    input_size = 32
    input_vec = np.random.randn(batch_size, input_size)

    updated_memory_with_input, attn_weights_with_input = rm.forward(memory, input_vec)

    print(f"  Input shape: {input_vec.shape}")
    print(f"  Updated memory shape: {updated_memory_with_input.shape}")
    print(f"  Attention weights shape: {attn_weights_with_input.shape}")

    assert updated_memory_with_input.shape == (batch_size, num_slots, slot_size), \
        f"Updated memory shape mismatch"
    print(f"  Output shape correct: PASS")

    # 如果提供了输入，记忆应该不同
    assert not np.allclose(updated_memory, updated_memory_with_input), \
        "Input should affect memory"
    print(f"  Input affects memory: PASS")

    # 测试多次前向传播 (模拟序列)
    print("\n[Test 5] Multiple forward passes")
    memory_seq = rm.reset_memory(batch_size)
    memories = [memory_seq]

    for t in range(5):
        input_t = np.random.randn(batch_size, input_size)
        memory_seq, _ = rm.forward(memory_seq, input_t)
        memories.append(memory_seq)

    print(f"  Processed {len(memories)-1} timesteps")

    # 检查记忆随时间的演变
    for t in range(1, len(memories)):
        assert not np.allclose(memories[0], memories[t]), \
            f"Memory should change at timestep {t}"
    print(f"  Memory evolves over time: PASS")

    # 测试无门控
    print("\n[Test 6] Without gating")
    rm_no_gate = RelationalMemory(
        num_slots=num_slots,
        slot_size=slot_size,
        num_heads=num_heads,
        use_gate=False,
        use_input_attention=False
    )

    memory_no_gate = rm_no_gate.reset_memory(batch_size)
    updated_no_gate, _ = rm_no_gate.forward(memory_no_gate)

    print(f"  Forward pass without gate: PASS")
    assert updated_no_gate.shape == (batch_size, num_slots, slot_size), \
        "Shape mismatch without gate"
    print(f"  Output shape correct: PASS")

    # 测试不同配置
    print("\n[Test 7] Different configurations")
    configs = [
        {'num_slots': 8, 'slot_size': 64, 'num_heads': 4},
        {'num_slots': 4, 'slot_size': 128, 'num_heads': 8},
        {'num_slots': 16, 'slot_size': 32, 'num_heads': 2},
    ]

    for i, config in enumerate(configs):
        test_rm = RelationalMemory(**config)
        test_memory = test_rm.reset_memory(batch_size)
        test_updated, test_attn = test_rm.forward(test_memory)

        assert test_updated.shape == (batch_size, config['num_slots'], config['slot_size']), \
            f"Config {i} failed"
        assert test_attn.shape == (batch_size, config['num_heads'], config['num_slots'], config['num_slots']), \
            f"Config {i} attention shape failed"
        print(f"  Config {i+1} (slots={config['num_slots']}, size={config['slot_size']}, heads={config['num_heads']}): PASS")

    print("\n" + "=" * 80)
    print("Relational Memory Core: ALL TESTS PASSED")
    print("=" * 80 + "\n")


def demonstrate_relational_reasoning():
    """演示关系记忆如何实现推理 (Demonstrate how relational memory enables reasoning)。"""
    print("=" * 80)
    print("Demonstrating Relational Reasoning Capabilities (演示关系推理能力)")
    print("=" * 80)

    np.random.seed(42)

    batch_size = 1
    num_slots = 4
    slot_size = 64
    num_heads = 2

    print("\nScenario: Memory slots representing entities that need to interact")
    print(f"  num_slots: {num_slots} (e.g., 4 objects being tracked)")
    print(f"  slot_size: {slot_size} (feature dimension)")
    print(f"  num_heads: {num_heads} (different types of relationships)")

    rm = RelationalMemory(
        num_slots=num_slots,
        slot_size=slot_size,
        num_heads=num_heads,
        use_gate=True,
        use_input_attention=True
    )

    # 初始化记忆，每个槽有不同的模式
    memory = rm.reset_memory(batch_size)

    # 模拟使槽有所不同
    for slot in range(num_slots):
        memory[0, slot, :] += np.random.randn(slot_size) * 0.5

    print("\n[Observation 1] Initial memory state")
    print(f"  Memory shape: {memory.shape}")
    print(f"  Memory initialized with distinct patterns per slot")

    # 前向传播以查看注意力模式
    updated_memory, attn_weights = rm.forward(memory)

    print("\n[Observation 2] Attention patterns after one step")
    print(f"  Attention weights shape: {attn_weights.shape}")
    print(f"\n  Attention matrix (head 0):")
    print(f"  Rows = query slots, Cols = key slots")
    print(f"  Values show how much each slot attends to others\n")

    # 显示第一个头的注意力
    attn_head0 = attn_weights[0, 0]  # (num_slots, num_slots)
    for i in range(num_slots):
        row_str = "  Slot " + str(i) + " -> ["
        for j in range(num_slots):
            row_str += f"{attn_head0[i, j]:.3f}"
            if j < num_slots - 1:
                row_str += ", "
        row_str += "]"
        print(row_str)

    # 检查哪些槽具有高相互注意力
    print("\n[Observation 3] Relational interactions")
    threshold = 0.3
    for i in range(num_slots):
        for j in range(i + 1, num_slots):
            mutual_attn = attn_head0[i, j] + attn_head0[j, i]
            if mutual_attn > threshold:
                print(f"  Strong interaction between Slot {i} and Slot {j} (score: {mutual_attn:.3f})")

    # 模拟输入序列
    print("\n[Observation 4] Evolution with inputs")
    memory_t = memory
    input_sequence = [np.random.randn(batch_size, 32) for _ in range(3)]

    for t, input_t in enumerate(input_sequence):
        memory_t, attn_t = rm.forward(memory_t, input_t)
        mean_attn = np.mean(attn_t[0, 0])
        print(f"  Step {t+1}: Mean attention = {mean_attn:.4f}")

    print("\n[Key Insights]")
    print("  1. Memory slots can attend to each other, enabling relational reasoning (记忆槽可以相互关注，实现关系推理)")
    print("  2. Different attention heads can capture different types of relations (不同的注意力头可以捕捉不同类型的关系)")
    print("  3. Memory evolves over time while maintaining multiple representations (记忆随时间演变，同时保持多重表示)")
    print("  4. This enables reasoning about relationships between stored entities (这使得能够对存储实体之间的关系进行推理)")
    print("  5. Unlike single-vector RNN states, can maintain distinct concepts simultaneously (不同于单向量 RNN 状态，可以同时维护不同的概念)")

    print("\n" + "=" * 80 + "\n")


def main():
    """运行所有测试和演示 (Run all tests and demonstrations)。"""
    print("\n" + "=" * 80)
    print(" " * 20 + "RELATIONAL MEMORY CORE TEST SUITE")
    print(" " * 25 + "Paper 18: Relational RNN - Task P2-T1")
    print("=" * 80 + "\n")

    # 运行测试
    test_layer_norm()
    test_gated_update()
    test_init_memory()
    test_relational_memory()
    demonstrate_relational_reasoning()

    print("=" * 80)
    print(" " * 25 + "ALL TESTS COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print("\nSummary of Implementation:")
    print("  - layer_norm(): Normalizes activations for training stability")
    print("  - gated_update(): Controls information flow with learned gates")
    print("  - init_memory(): Initializes memory slots with small random values")
    print("  - RelationalMemory class: Core module with multi-head self-attention")
    print("\nKey Features:")
    print("  - Multi-head self-attention across memory slots")
    print("  - Residual connections for gradient flow")
    print("  - Layer normalization for stability")
    print("  - Optional gated updates for selective memory retention")
    print("  - Optional input attention for incorporating new information")
    print("\nRelational Reasoning Aspect:")
    print("  - Memory slots can attend to each other via self-attention")
    print("  - Enables modeling relationships between stored entities")
    print("  - Different attention heads capture different relational patterns")
    print("  - Maintains multiple distinct representations simultaneously")
    print("  - Superior to single-vector hidden states for complex reasoning")
    print("\nAll tests passed with batch=2, slots=4, slot_size=64, heads=2")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
