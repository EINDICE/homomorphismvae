
#!/usr/bin/env python3
"""
群表示方法测试脚本
=================

本脚本用于测试和比较homomorphismvae中的不同群表示方法，使用相同的数据进行测试。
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

def main():
    # 设置随机种子以确保可重现性
    torch.manual_seed(42)
    np.random.seed(42)

    # 任务参数
    n_action_units = 4      # 动作向量的维度
    dim_representation = 8  # 表示空间的维度
    batch_size = 10         # 批次大小

    # 生成随机测试数据
    a = torch.randn(batch_size, n_action_units)  # 动作向量
    z = torch.randn(batch_size, dim_representation)  # 表示向量

    print(f"动作向量形状: {a.shape}")
    print(f"表示向量形状: {z.shape}")
    print(f"\n动作向量示例:\n{a[0]}")
    print(f"\n表示向量示例:\n{z[0]}")

    # 创建MLP表示
    mlp_repr = MLPRepresentation(
        n_action_units=n_action_units,
        dim_representation=dim_representation,
        hidden_units=[64, 32],
        activation=torch.nn.ReLU(),
        exponential_map=True
    )

    # 创建块MLP表示
    block_mlp_repr = BlockMLPRepresentation(
        n_action_units=n_action_units,
        dim_representation=dim_representation,
        dims=[2, 2, 4],  # 各块的维度，总和等于dim_representation
        hidden_units=[32, 16],
        activation=torch.nn.ReLU(),
        exponential_map=True
    )

    # 创建正交矩阵表示
    orthogonal_repr = OrthogonalMatrix(
        dim_representation=dim_representation,
        device='cpu',
        learn_params=False,
        specified_step=0.1
    )

    print("\n已创建三种不同的群表示方法")

    # 测试MLP表示法
    print("\n===== 测试MLP表示法 =====")
    R_mlp = mlp_repr(a)
    print(f"MLP表示矩阵形状: {R_mlp.shape}")
    z_mlp = mlp_repr.act(a, z)
    print(f"变换后向量形状: {z_mlp.shape}")
    det_mlp = torch.det(R_mlp[0])
    print(f"\n第一个表示矩阵的行列式: {det_mlp.item():.6f}")
    print("\n第一个表示矩阵:")
    print(R_mlp[0].detach().numpy())
    print("\n原始向量:")
    print(z[0].detach().numpy())
    print("\n变换后向量:")
    print(z_mlp[0].detach().numpy())

    # 测试块MLP表示法
    print("\n===== 测试块MLP表示法 =====")
    R_block_mlp = block_mlp_repr(a)
    print(f"块MLP表示矩阵形状: {R_block_mlp.shape}")
    z_block_mlp = block_mlp_repr.act(a, z)
    print(f"变换后向量形状: {z_block_mlp.shape}")
    det_block_mlp = torch.det(R_block_mlp[0])
    print(f"\n第一个表示矩阵的行列式: {det_block_mlp.item():.6f}")
    print("\n第一个表示矩阵:")
    print(R_block_mlp[0].detach().numpy())
    print("\n原始向量:")
    print(z[0].detach().numpy())
    print("\n变换后向量:")
    print(z_block_mlp[0].detach().numpy())

    # 测试正交矩阵表示法
    print("\n===== 测试正交矩阵表示法 =====")
    R_orthogonal = orthogonal_repr(a)
    print(f"正交矩阵表示形状: {R_orthogonal.shape}")
    z_orthogonal = orthogonal_repr.act(a, z)
    print(f"变换后向量形状: {z_orthogonal.shape}")
    det_orthogonal = torch.det(R_orthogonal[0])
    print(f"\n第一个表示矩阵的行列式: {det_orthogonal.item():.6f} (应接近1)")
    orthogonal_check = torch.matmul(R_orthogonal[0].t(), R_orthogonal[0])
    print("\n正交性检查 (R^T * R 应接近单位矩阵):")
    print(orthogonal_check.detach().numpy())
    print("\n第一个表示矩阵:")
    print(R_orthogonal[0].detach().numpy())
    print("\n原始向量:")
    print(z[0].detach().numpy())
    print("\n变换后向量:")
    print(z_orthogonal[0].detach().numpy())

    # 比较三种方法的结果
    print("\n===== 比较三种方法的结果 =====")
    diff_mlp_block = torch.norm(z_mlp - z_block_mlp, dim=1)
    diff_mlp_orth = torch.norm(z_mlp - z_orthogonal, dim=1)
    diff_block_orth = torch.norm(z_block_mlp - z_orthogonal, dim=1)

    print("变换后向量之间的平均差异:")
    print(f"MLP vs 块MLP: {diff_mlp_block.mean().item():.6f}")
    print(f"MLP vs 正交矩阵: {diff_mlp_orth.mean().item():.6f}")
    print(f"块MLP vs 正交矩阵: {diff_block_orth.mean().item():.6f}")

    # 可视化变换后的向量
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
        plt.savefig("group_representation_comparison.png")
        print("\n已保存可视化结果到 group_representation_comparison.png")
    except Exception as e:
        print(f"\n可视化失败: {e}")

    # 测试不同动作向量的效果
    print("\n===== 测试不同动作向量的效果 =====")
    try:
        scales = [0.1, 0.5, 1.0, 2.0, 5.0]
        base_action = torch.randn(1, n_action_units)

        plt.figure(figsize=(15, 10))

        for i, scale in enumerate(scales):
            # 缩放动作向量
            scaled_action = base_action * scale

            # 应用三种表示方法
            z_mlp_scaled = mlp_repr.act(scaled_action, z[0:1])
            z_block_scaled = block_mlp_repr.act(scaled_action, z[0:1])
            z_orthogonal_scaled = orthogonal_repr.act(scaled_action, z[0:1])

            # 绘制结果
            plt.subplot(2, 3, i+1)
            plt.title(f"动作缩放: {scale}")

            # 绘制原始向量
            plt.arrow(0, 0, z[0, 0].item(), z[0, 1].item(), 
                      head_width=0.05, head_length=0.1, fc='black', ec='black', label='原始')

            # 绘制变换后的向量
            plt.arrow(0, 0, z_mlp_scaled[0, 0].item(), z_mlp_scaled[0, 1].item(), 
                      head_width=0.05, head_length=0.1, fc='red', ec='red', label='MLP')
            plt.arrow(0, 0, z_block_scaled[0, 0].item(), z_block_scaled[0, 1].item(), 
                      head_width=0.05, head_length=0.1, fc='green', ec='green', label='块MLP')
            plt.arrow(0, 0, z_orthogonal_scaled[0, 0].item(), z_orthogonal_scaled[0, 1].item(), 
                      head_width=0.05, head_length=0.1, fc='blue', ec='blue', label='正交矩阵')

            # 设置坐标轴范围
            max_val = max(abs(z[0, 0].item()), abs(z[0, 1].item()),
                          abs(z_mlp_scaled[0, 0].item()), abs(z_mlp_scaled[0, 1].item()),
                          abs(z_block_scaled[0, 0].item()), abs(z_block_scaled[0, 1].item()),
                          abs(z_orthogonal_scaled[0, 0].item()), abs(z_orthogonal_scaled[0, 1].item())) * 1.2
            plt.xlim(-max_val, max_val)
            plt.ylim(-max_val, max_val)

            if i == 0:
                plt.legend(loc='upper right')

            plt.grid(True)

        plt.tight_layout()
        plt.savefig("group_representation_scaled_actions.png")
        print("已保存不同动作缩放的可视化结果到 group_representation_scaled_actions.png")
    except Exception as e:
        print(f"\n不同动作缩放的可视化失败: {e}")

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
