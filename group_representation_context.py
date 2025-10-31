
#!/usr/bin/env python3
"""
群表示方法的上下文和功能解释
==========================

本文档详细解释homomorphismvae中三种群表示方法的上下文、数学原理和应用场景。
"""

# 导入必要的库
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 导入群表示类
from displacementae.grouprepr.mlp_representation import MLPRepresentation
from displacementae.grouprepr.block_mlp_representation import BlockMLPRepresentation
from displacementae.grouprepr.blockrots.orthogonal import OrthogonalMatrix

def explain_mlp_representation():
    """
    MLP表示法的上下文和功能解释
    ========================

    数学背景:
    --------
    MLP表示法是一种通用的群表示方法，它通过多层感知机(MLP)将抽象的动作向量映射到矩阵空间。
    这种方法基于群表示论的基本概念：群表示是一个从群G到一般线性群GL(n)的同态映射:

    ρ: G → GL(n)

    其中GL(n)是n×n可逆矩阵的集合。在homomorphismvae中，我们使用神经网络来近似这个映射。

    实现原理:
    --------
    1. 输入动作向量a ∈ R^n_action_units
    2. 通过VarPhi函数进行变换: a' = φ(a)
    3. 将a'输入到MLP网络中生成矩阵参数: R = MLP(a')
    4. 重塑为矩阵形状: R ∈ R^{dim_representation × dim_representation}
    5. 可选: 使用指数映射确保可逆性: R' = exp(R)

    应用场景:
    --------
    - 当群结构复杂或未知时
    - 需要高度灵活的表示能力时
    - 没有特定群结构约束时
    - 表示空间中的变换需要高度非线性时

    优点:
    ----
    - 表达能力最强，可以逼近任意连续函数
    - 适用于任何群结构
    - 可以学习复杂的非线性变换

    缺点:
    ----
    - 参数数量最多，容易过拟合
    - 训练难度较高
    - 缺乏结构约束，可能需要额外的正则化
    """
    print("MLP表示法解释:")
    print("1. 这是一种通用的群表示方法，通过多层感知机将动作向量映射到矩阵空间")
    print("2. 基于群表示论，将群元素映射到可逆矩阵")
    print("3. 适用于复杂或未知的群结构")
    print("4. 优点是表达能力强，缺点是参数多、训练难度高")

    # 创建示例
    n_action_units = 5
    dim_representation = 8
    mlp_repr = MLPRepresentation(
        n_action_units=n_action_units,
        dim_representation=dim_representation,
        hidden_units=[64, 32],
        exponential_map=True
    )

    # 生成示例矩阵
    a = torch.randn(1, n_action_units)
    R = mlp_repr(a)

    print(f"\n示例: 动作向量形状 {a.shape} -> 表示矩阵形状 {R.shape}")
    print(f"矩阵行列式: {torch.det(R[0]).item():.6f}")
    print(f"参数数量: {sum(p.numel() for p in mlp_repr.parameters())}")

def explain_block_mlp_representation():
    """
    块MLP表示法的上下文和功能解释
    ==========================

    数学背景:
    --------
    块MLP表示法基于群表示论中的直和分解概念。如果一个群G的作用空间可以分解为多个不变子空间，
    那么群表示可以表示为块对角矩阵:

    ρ(g) = diag(ρ₁(g), ρ₂(g), ..., ρₖ(g))

    其中每个ρᵢ是群G在子空间Vᵢ上的表示。这种结构在物理系统中很常见，例如多体系统中的独立子系统。

    实现原理:
    --------
    1. 将表示空间分解为多个子空间: V = V₁ ⊕ V₂ ⊕ ... ⊕ Vₖ
    2. 为每个子空间创建独立的MLP表示: ρᵢ: a → Rᵢ
    3. 将各个子表示组装成块对角矩阵:
       ρ(a) = [R₁  0  ...  0]
              [ 0  R₂ ...  0]
              [ ... ... ... ...]
              [ 0  0  ...  Rₖ]

    应用场景:
    --------
    - 当群作用可以分解为多个独立子空间时
    - 表示空间具有自然分块结构时
    - 需要在保持灵活性的同时减少参数数量时
    - 多模态或多组件系统

    优点:
    ----
    - 参数数量少于完整MLP
    - 保持了部分灵活性
    - 具有一定的结构约束
    - 更容易解释和理解

    缺点:
    ----
    - 需要预先知道子空间的分解
    - 表达能力受限于块结构
    - 不适用于高度纠缠的群作用
    """
    print("\n块MLP表示法解释:")
    print("1. 基于群表示论中的直和分解概念，生成块对角矩阵")
    print("2. 将表示空间分解为多个子空间，每个子空间有独立的MLP表示")
    print("3. 适用于可以分解为多个独立子空间的群作用")
    print("4. 优点是参数较少、有结构约束，缺点是需要预先知道子空间分解")

    # 创建示例
    n_action_units = 5
    dim_representation = 8
    dims = [2, 2, 4]  # 各块的维度
    block_mlp_repr = BlockMLPRepresentation(
        n_action_units=n_action_units,
        dim_representation=dim_representation,
        dims=dims,
        hidden_units=[32, 16],
        exponential_map=True
    )

    # 生成示例矩阵
    a = torch.randn(1, n_action_units)
    R = block_mlp_repr(a)

    print(f"\n示例: 动作向量形状 {a.shape} -> 表示矩阵形状 {R.shape}")
    print(f"块维度: {dims}")
    print(f"矩阵行列式: {torch.det(R[0]).item():.6f}")
    print(f"参数数量: {sum(p.numel() for p in block_mlp_repr.parameters())}")

    # 显示块对角结构
    print("\n块对角矩阵结构:")
    for i in range(len(dims)):
        start = sum(dims[:i])
        end = sum(dims[:i+1])
        block = R[0, start:end, start:end]
        print(f"块 {i+1} (形状 {block.shape}):")
        print(block.detach().numpy())

def explain_orthogonal_matrix():
    """
    正交矩阵表示法的上下文和功能解释
    ==============================

    数学背景:
    --------
    正交矩阵表示法专门用于生成正交群O(n)或特殊正交群SO(n)的表示。正交群是保持向量长度和角度不变的
    线性变换群，在物理系统中对应于刚体旋转、反射等操作。正交矩阵满足:

    R^T R = I
    det(R) = ±1 (对于O(n)) 或 det(R) = 1 (对于SO(n))

    在homomorphismvae中，通过2×2旋转块来构建更大的正交矩阵，确保生成的矩阵总是正交的。

    实现原理:
    --------
    1. 将表示空间分解为多个2维子空间: V = R² ⊕ R² ⊕ ... ⊕ R²
    2. 对于每个2维子空间，生成2×2旋转矩阵:
       Rᵢ(θᵢ) = [cos(θᵢ) -sin(θᵢ)]
                 [sin(θᵢ)  cos(θᵢ)]
    3. 将各个旋转块组装成块对角正交矩阵:
       R = diag(R₁(θ₁), R₂(θ₂), ..., Rₖ(θₖ))

    应用场景:
    --------
    - 当群是旋转群或正交群时
    - 需要保持向量长度不变时
    - 表示空间中的变换是刚性变换时
    - 物理系统中的刚体运动

    优点:
    ----
    - 参数数量最少
    - 天然保证正交性，不需要额外约束
    - 训练稳定，容易优化
    - 具有明确的几何解释

    缺点:
    ----
    - 只适用于正交群，表达能力有限
    - 表示空间维度必须是偶数
    - 不适用于需要缩放或剪切的变换
    """
    print("\n正交矩阵表示法解释:")
    print("1. 专门用于生成正交群O(n)或特殊正交群SO(n)的表示")
    print("2. 通过2×2旋转块构建更大的正交矩阵，保证矩阵总是正交的")
    print("3. 适用于旋转群或需要保持向量长度不变的变换")
    print("4. 优点是参数最少、天然保证正交性，缺点是只适用于正交群")

    # 创建示例
    dim_representation = 8  # 必须是偶数
    orthogonal_repr = OrthogonalMatrix(dim_representation=dim_representation)

    # 生成示例矩阵
    a = torch.randn(1, dim_representation // 2)
    R = orthogonal_repr(a)

    print(f"\n示例: 动作向量形状 {a.shape} -> 表示矩阵形状 {R.shape}")
    print(f"矩阵行列式: {torch.det(R[0]).item():.6f} (应接近±1)")

    # 检查正交性
    R_T_R = torch.matmul(R[0].t(), R[0])
    orthogonality_error = torch.norm(R_T_R - torch.eye(dim_representation)).item()
    print(f"正交性误差 (R^T R - I 的范数): {orthogonality_error:.6f} (应接近0)")

    print(f"参数数量: {sum(p.numel() for p in orthogonal_repr.parameters())}")

    # 显示2×2旋转块
    print("\n2×2旋转块结构:")
    for i in range(dim_representation // 2):
        block = R[0, 2*i:2*i+2, 2*i:2*i+2]
        print(f"旋转块 {i+1}:")
        print(block.detach().numpy())

def compare_contexts():
    """
    比较三种表示方法的上下文和应用
    """
    print("\n===== 三种表示方法的比较 =====")
    print("\n1. 数学背景比较:")
    print("   - MLP表示法: 通用群表示，基于神经网络逼近")
    print("   - 块MLP表示法: 基于直和分解的块对角表示")
    print("   - 正交矩阵表示法: 专门用于正交群的表示")

    print("\n2. 结构约束比较:")
    print("   - MLP表示法: 无结构约束，完全灵活")
    print("   - 块MLP表示法: 块对角结构约束")
    print("   - 正交矩阵表示法: 正交性约束")

    print("\n3. 参数效率比较:")
    print("   - MLP表示法: 参数最多，表达能力最强")
    print("   - 块MLP表示法: 参数中等，表达能力中等")
    print("   - 正交矩阵表示法: 参数最少，表达能力有限")

    print("\n4. 适用场景比较:")
    print("   - MLP表示法: 复杂或未知的群结构")
    print("   - 块MLP表示法: 可分解为子空间的群结构")
    print("   - 正交矩阵表示法: 旋转群或正交群")

    print("\n5. 训练难度比较:")
    print("   - MLP表示法: 训练难度最高")
    print("   - 块MLP表示法: 训练难度中等")
    print("   - 正交矩阵表示法: 训练难度最低")

def main():
    """主函数，解释三种表示方法"""
    print("群表示方法的上下文和功能解释")
    print("=" * 50)

    # 解释三种表示方法
    explain_mlp_representation()
    explain_block_mlp_representation()
    explain_orthogonal_matrix()

    # 比较三种方法
    compare_contexts()

    print("\n===== 总结 =====")
    print("三种群表示方法各有特点，适用于不同的应用场景:")
    print("\n1. MLP表示法是最通用的方法，适用于任何群结构，但参数最多")
    print("2. 块MLP表示法提供了结构约束和参数效率的折中")
    print("3. 正交矩阵表示法专门用于正交群，参数最少但表达能力有限")
    print("\n选择哪种方法取决于具体的应用场景、群结构和计算资源。")

if __name__ == "__main__":
    main()
