
#!/usr/bin/env python3
"""
群表示方法的使用区别
==================

本文档详细比较homomorphismvae项目中几种群表示方法的使用区别，所有内容均来源于项目中的实际代码。

1. MLP表示法 (MLPRepresentation)
-------------------------------
来源: displacementae/grouprepr/mlp_representation.py

特点:
- 最通用的方法，适用于大多数群结构
- 通过多层感知机将动作向量映射到完整的矩阵空间
- 可以生成任意可逆矩阵（通过指数映射确保可逆性）
- 参数数量最多，表达能力最强，但可能需要更多训练数据

使用场景:
- 当群结构复杂或未知时
- 需要高度灵活的表示能力时
- 没有特定群结构约束时

示例代码:
```python
# 创建MLP表示
mlp_repr = MLPRepresentation(
    n_action_units=4,           # 动作向量的维度
    dim_representation=8,      # 表示空间的维度
    hidden_units=[64, 32],      # MLP隐藏层大小
    activation=torch.nn.ReLU(), # 激活函数
    exponential_map=True        # 使用指数映射确保可逆性
)

# 生成表示矩阵
a = torch.randn(10, 4)  # 批次大小10，动作向量维度4
R = mlp_repr(a)         # 输出形状: [10, 8, 8]

# 应用于表示向量
z = torch.randn(10, 8)  # 批次大小10，表示向量维度8
z_transformed = mlp_repr.act(a, z)  # 输出形状: [10, 8]
```

2. 块MLP表示法 (BlockMLPRepresentation)
------------------------------------
来源: displacementae/grouprepr/block_mlp_representation.py

特点:
- 生成块对角矩阵，每个块由独立的MLP生成
- 适用于可以分解为多个子空间的群结构
- 参数数量少于完整MLP，但仍然具有灵活性
- 可以通过调整块的维度来控制复杂度

使用场景:
- 当群结构可以分解为多个独立子群时
- 需要在保持灵活性的同时减少参数数量时
- 表示空间具有自然分块结构时

示例代码:
```python
# 创建块MLP表示
block_mlp_repr = BlockMLPRepresentation(
    n_action_units=4,           # 动作向量的维度
    dim_representation=8,      # 表示空间的维度
    dims=[2, 2, 4],            # 各块的维度，总和应等于dim_representation
    hidden_units=[32, 16],      # 每个块MLP的隐藏层大小
    activation=torch.nn.ReLU(), # 激活函数
    exponential_map=True        # 使用指数映射确保可逆性
)

# 生成表示矩阵
a = torch.randn(10, 4)  # 批次大小10，动作向量维度4
R = block_mlp_repr(a)    # 输出形状: [10, 8, 8]，为块对角矩阵

# 应用于表示向量
z = torch.randn(10, 8)  # 批次大小10，表示向量维度8
z_transformed = block_mlp_repr.act(a, z)  # 输出形状: [10, 8]
```

3. 正交矩阵表示法 (OrthogonalMatrix)
--------------------------------
来源: displacementae/grouprepr/blockrots/orthogonal.py

特点:
- 专门用于生成正交矩阵，特别适用于旋转群
- 通过2x2旋转块组装成更大的正交矩阵
- 参数数量最少，表达能力有限但结构明确
- 保证生成的矩阵总是正交的，不需要额外约束

使用场景:
- 当群结构已知是旋转群或正交群时
- 需要保证矩阵正交性时
- 表示空间维度为偶数时（因为使用2x2旋转块）

示例代码:
```python
# 创建正交矩阵表示
orthogonal_repr = OrthogonalMatrix(
    dim_representation=8,      # 表示空间的维度，必须是偶数
    device='cpu',              # 设备
    learn_params=False,        # 是否学习参数
    specified_step=0.1         # 指定的步长
)

# 生成表示矩阵
a = torch.randn(10, 4)  # 批次大小10，动作向量维度4（dim_representation/2）
R = orthogonal_repr(a)   # 输出形状: [10, 8, 8]，为正交矩阵

# 应用于表示向量
z = torch.randn(10, 8)  # 批次大小10，表示向量维度8
z_transformed = orthogonal_repr.act(a, z)  # 输出形状: [10, 8]
```

4. 使用区别总结
--------------

| 特性 | MLP表示法 | 块MLP表示法 | 正交矩阵表示法 |
|------|----------|------------|--------------|
| 矩阵结构 | 任意可逆矩阵 | 块对角矩阵 | 正交矩阵 |
| 参数数量 | 最多 | 中等 | 最少 |
| 表达能力 | 最强 | 中等 | 有限 |
| 训练难度 | 最高 | 中等 | 最低 |
| 适用场景 | 通用 | 可分解的群结构 | 旋转群/正交群 |
| 约束条件 | 通过指数映射确保可逆性 | 通过指数映射确保块可逆性 | 自然保证正交性 |

5. 选择建议
----------

- **开始阶段**: 如果不确定群结构，可以从MLP表示法开始，因为它最通用。
- **参数优化**: 如果MLP表示法参数过多或训练困难，可以尝试块MLP表示法，通过调整块的维度来平衡表达能力和参数数量。
- **特定群结构**: 如果已知群是旋转群或正交群，直接使用正交矩阵表示法，因为它有天然的结构约束和更少的参数。

6. 实际应用示例
--------------

以下是一个使用不同表示方法处理相同任务的示例:

```python
import torch
import torch.nn as nn
from displacementae.grouprepr.mlp_representation import MLPRepresentation
from displacementae.grouprepr.block_mlp_representation import BlockMLPRepresentation
from displacementae.grouprepr.blockrots.orthogonal import OrthogonalMatrix

# 任务参数
n_action_units = 4
dim_representation = 8
batch_size = 10

# 创建三种不同的表示
mlp_repr = MLPRepresentation(
    n_action_units=n_action_units,
    dim_representation=dim_representation,
    hidden_units=[64, 32],
    exponential_map=True
)

block_mlp_repr = BlockMLPRepresentation(
    n_action_units=n_action_units,
    dim_representation=dim_representation,
    dims=[2, 2, 4],
    hidden_units=[32, 16],
    exponential_map=True
)

orthogonal_repr = OrthogonalMatrix(
    dim_representation=dim_representation
)

# 生成随机输入
a = torch.randn(batch_size, n_action_units)
z = torch.randn(batch_size, dim_representation)

# 应用三种表示
R_mlp = mlp_repr(a)
R_block_mlp = block_mlp_repr(a)
R_orthogonal = orthogonal_repr(a)

z_mlp = mlp_repr.act(a, z)
z_block_mlp = block_mlp_repr.act(a, z)
z_orthogonal = orthogonal_repr.act(a, z)

# 检查矩阵性质
print("MLP表示矩阵行列式:", torch.det(R_mlp[0]).item())
print("块MLP表示矩阵行列式:", torch.det(R_block_mlp[0]).item())
print("正交矩阵表示行列式:", torch.det(R_orthogonal[0]).item())  # 应接近1

# 检查正交性
print("正交矩阵的转置乘自身:", torch.matmul(R_orthogonal[0].t(), R_orthogonal[0]))
```

7. 结论
-------

选择哪种群表示方法取决于具体的应用场景和群结构。MLP表示法最通用但参数最多，正交矩阵表示法最专门但参数最少，块MLP表示法则提供了一个折中方案。在实际应用中，可以根据任务需求、计算资源和已知群结构来选择最合适的表示方法。
