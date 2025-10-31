
#!/usr/bin/env python3
"""
使用原作者测试数据的群表示方法测试脚本
=====================================

本脚本基于原作者的测试数据和方法，测试和比较homomorphismvae中的不同群表示方法。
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
from displacementae.grouprepr.varphi import VarPhi

def test_mlp_representation():
    """测试MLP表示法，使用原作者的测试参数"""
    print("===== 测试MLP表示法 =====")

    # 使用原作者的测试参数 (来源: tests/grouprepr/test_mlp_representation.py)
    n_action_units = 5
    n_repr_units = 3
    hidden_units = []

    # 创建MLP表示
    repr = MLPRepresentation(n_action_units, n_repr_units, hidden_units)

    # 测试初始化
    print(f"参数数量: {sum(p.numel() for p in repr.parameters())}")

    # 测试前向传播 (来源: tests/grouprepr/test_mlp_representation.py 第24-27行)
    batch_size = 10
    a = torch.rand((batch_size, n_action_units))
    R = repr(a)
    print(f"表示矩阵形状: {R.shape}")
    assert list(R.shape) == [batch_size, n_repr_units, n_repr_units], "矩阵形状不正确"

    # 测试动作应用 (来源: tests/grouprepr/test_mlp_representation.py 第36-40行)
    z = torch.rand((batch_size, n_repr_units))
    z_out = repr.act(a, z)
    print(f"变换后向量形状: {z_out.shape}")
    assert z_out.shape == z.shape, "变换后向量形状不正确"

    # 获取示例表示
    example_R = repr.get_example_repr()
    print(f"示例表示矩阵形状: {example_R.shape}")

    return repr, a, z, R, z_out

def test_block_mlp_representation():
    """测试块MLP表示法，使用原作者的测试参数"""
    print("\n===== 测试块MLP表示法 =====")

    # 使用原作者的测试参数 (来源: tests/grouprepr/test_block_mlp_representation.py)
    n_action_units = 5
    n_repr_units = 10
    dims = [5, 3, 2]
    hidden_units = []

    # 创建块MLP表示
    repr = BlockMLPRepresentation(n_action_units, n_repr_units, dims, hidden_units)

    # 测试初始化 (来源: tests/grouprepr/test_block_mlp_representation.py 第16-19行)
    print(f"累积维度: {repr.cumdims}")
    assert repr.cumdims == [0, 5, 8, 10], "累积维度不正确"
    print(f"子表示数量: {len(repr.subreps)}")
    assert len(repr.subreps) == 3, "子表示数量不正确"
    subrepr_dim = [subrepr.dim_representation for subrepr in repr.subreps]
    print(f"子表示维度: {subrepr_dim}")
    assert subrepr_dim == dims, "子表示维度不正确"

    # 测试前向传播 (来源: tests/grouprepr/test_block_mlp_representation.py 第29-33行)
    batch_size = 10
    a = torch.rand((batch_size, n_action_units))
    R = repr(a)
    print(f"表示矩阵形状: {R.shape}")
    assert list(R.shape) == [batch_size, n_repr_units, n_repr_units], "矩阵形状不正确"

    # 检查块对角结构 (来源: tests/grouprepr/test_block_mlp_representation.py 第33行)
    print(f"非对角块元素和: {R[..., dims[0]:, :dims[0]].sum().item()}")
    assert not R[..., dims[0]:, :dims[0]].sum(), "非对角块元素不为0"

    # 测试动作应用 (来源: tests/grouprepr/test_block_mlp_representation.py 第44-48行)
    z = torch.rand((batch_size, n_repr_units))
    z_out = repr.act(a, z)
    print(f"变换后向量形状: {z_out.shape}")
    assert list(z_out.shape) == list(z.shape), "变换后向量形状不正确"

    # 验证矩阵乘法 (来源: tests/grouprepr/test_block_mlp_representation.py 第50-52行)
    R = repr(a)
    z_out_2 = torch.einsum('...ij,...j->...i', R, z)
    print(f"直接矩阵乘法与act方法结果是否一致: {(z_out == z_out_2).all().item()}")
    assert (z_out == z_out_2).all(), "直接矩阵乘法与act方法结果不一致"

    # 获取示例表示
    example_R = repr.get_example_repr()
    print(f"示例表示矩阵形状: {example_R.shape}")

    return repr, a, z, R, z_out

def test_orthogonal_matrix():
    """测试正交矩阵表示法"""
    print("\n===== 测试正交矩阵表示法 =====")

    # 创建正交矩阵表示
    dim_representation = 8  # 必须是偶数
    repr = OrthogonalMatrix(dim_representation=dim_representation)

    # 测试初始化
    print(f"动作单元数: {repr.n_action_units}")
    print(f"表示维度: {repr.dim_representation}")

    # 测试前向传播
    batch_size = 10
    n_action_units = dim_representation // 2
    a = torch.rand((batch_size, n_action_units))
    R = repr(a)
    print(f"表示矩阵形状: {R.shape}")
    assert list(R.shape) == [batch_size, dim_representation, dim_representation], "矩阵形状不正确"

    # 测试正交性
    R_T_R = torch.matmul(R.transpose(-2, -1), R)
    I = torch.eye(dim_representation).unsqueeze(0).expand(batch_size, -1, -1)
    orthogonality_error = torch.norm(R_T_R - I, dim=(-2, -1)).mean()
    print(f"正交性误差: {orthogonality_error.item():.6f}")

    # 测试行列式
    det = torch.det(R)
    print(f"行列式均值: {det.mean().item():.6f}")

    # 测试动作应用
    z = torch.rand((batch_size, dim_representation))
    z_out = repr.act(a, z)
    print(f"变换后向量形状: {z_out.shape}")
    assert z_out.shape == z.shape, "变换后向量形状不正确"

    # 测试向量长度保持
    z_norm = torch.norm(z, dim=-1)
    z_out_norm = torch.norm(z_out, dim=-1)
    norm_diff = torch.abs(z_norm - z_out_norm).mean()
    print(f"向量长度变化均值: {norm_diff.item():.6f}")

    # 获取示例表示
    example_R = repr.get_example_repr()
    print(f"示例表示矩阵形状: {example_R.shape}")

    return repr, a, z, R, z_out

def compare_representations():
    """比较三种表示方法"""
    print("\n===== 比较三种表示方法 =====")

    # 使用相同的参数创建三种表示
    n_action_units = 4
    dim_representation = 8

    # 创建三种表示
    mlp_repr = MLPRepresentation(
        n_action_units=n_action_units,
        dim_representation=dim_representation,
        hidden_units=[32, 16],
        exponential_map=True
    )

    block_mlp_repr = BlockMLPRepresentation(
        n_action_units=n_action_units,
        dim_representation=dim_representation,
        dims=[2, 2, 4],
        hidden_units=[16, 8],
        exponential_map=True
    )

    orthogonal_repr = OrthogonalMatrix(dim_representation=dim_representation)

    # 生成相同的测试数据
    batch_size = 10
    a = torch.rand((batch_size, n_action_units))
    z = torch.rand((batch_size, dim_representation))

    # 应用三种表示
    z_mlp = mlp_repr.act(a, z)
    z_block = block_mlp_repr.act(a, z)
    z_orthogonal = orthogonal_repr.act(a, z)

    # 计算变换后向量之间的差异
    diff_mlp_block = torch.norm(z_mlp - z_block, dim=1).mean()
    diff_mlp_orth = torch.norm(z_mlp - z_orthogonal, dim=1).mean()
    diff_block_orth = torch.norm(z_block - z_orthogonal, dim=1).mean()

    print("变换后向量之间的平均差异:")
    print(f"MLP vs 块MLP: {diff_mlp_block.item():.6f}")
    print(f"MLP vs 正交矩阵: {diff_mlp_orth.item():.6f}")
    print(f"块MLP vs 正交矩阵: {diff_block_orth.item():.6f}")

    # 计算参数数量
    mlp_params = sum(p.numel() for p in mlp_repr.parameters())
    block_mlp_params = sum(p.numel() for p in block_mlp_repr.parameters())
    orthogonal_params = sum(p.numel() for p in orthogonal_repr.parameters())

    print("\n参数数量:")
    print(f"MLP表示: {mlp_params}")
    print(f"块MLP表示: {block_mlp_params}")
    print(f"正交矩阵表示: {orthogonal_params}")

    # 可视化变换效果
    try:
        plt.figure(figsize=(15, 5))

        # 原始向量
        plt.subplot(1, 3, 1)
        plt.title("原始向量")
        plt.scatter(z[:, 0].detach().numpy(), z[:, 1].detach().numpy())
        plt.xlabel("维度 0")
        plt.ylabel("维度 1")

        # MLP变换后的向量
        plt.subplot(1, 3, 2)
        plt.title("MLP变换后的向量")
        plt.scatter(z_mlp[:, 0].detach().numpy(), z_mlp[:, 1].detach().numpy())
        plt.xlabel("维度 0")
        plt.ylabel("维度 1")

        # 正交矩阵变换后的向量
        plt.subplot(1, 3, 3)
        plt.title("正交矩阵变换后的向量")
        plt.scatter(z_orthogonal[:, 0].detach().numpy(), z_orthogonal[:, 1].detach().numpy())
        plt.xlabel("维度 0")
        plt.ylabel("维度 1")

        plt.tight_layout()
        plt.savefig("group_representation_comparison_original.png")
        print("\n已保存可视化结果到 group_representation_comparison_original.png")
    except Exception as e:
        print(f"\n可视化失败: {e}")

def main():
    """主函数，执行所有测试"""
    # 设置随机种子以确保可重现性
    torch.manual_seed(42)
    np.random.seed(42)

    # 测试三种表示方法
    mlp_repr, a_mlp, z_mlp, R_mlp, z_out_mlp = test_mlp_representation()
    block_repr, a_block, z_block, R_block, z_out_block = test_block_mlp_representation()
    orth_repr, a_orth, z_orth, R_orth, z_out_orth = test_orthogonal_matrix()

    # 比较三种表示方法
    compare_representations()

    # 总结
    print("\n===== 总结 =====")
    print("通过以上测试，我们可以观察到三种群表示方法的特点：")
    print("\n1. MLP表示法：")
    print("   - 可以生成任意可逆矩阵")
    print("   - 参数最多，表达能力最强")
    print("   - 变换效果最灵活")
    print("\n2. 块MLP表示法：")
    print("   - 生成块对角矩阵")
    print("   - 参数数量中等")
    print("   - 变换效果在局部空间内灵活")
    print("\n3. 正交矩阵表示法：")
    print("   - 只生成正交矩阵")
    print("   - 参数最少")
    print("   - 变换效果保持向量的长度不变")
    print("\n选择哪种方法取决于具体的应用场景和需求。")

if __name__ == "__main__":
    main()
