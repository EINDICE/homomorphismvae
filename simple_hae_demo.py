
#!/usr/bin/env python3
"""
简化的HomomorphismVAE演示
========================

这个演示实现了HomomorphismVAE的核心概念，帮助理解其工作原理。
我们将创建一个简单的例子，其中：
1. 群表示将动作转换为可逆矩阵
2. 自编码器编码和解码观测
3. 同态映射保持群结构
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# 设置随机种子以确保结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 定义简单的群表示 - 将动作转换为旋转矩阵
class SimpleRotationRepresentation(nn.Module):
    """
    简单的旋转表示，将一维动作转换为2D旋转矩阵
    这是最简单的群表示例子，旋转群SO(2)
    """
    def __init__(self):
        super().__init__()

    def forward(self, a):
        """
        将角度转换为2D旋转矩阵
        a: 角度，形状为 [batch_size, 1]
        返回: 旋转矩阵，形状为 [batch_size, 2, 2]
        """
        batch_size = a.shape[0]
        angles = a.squeeze()  # 去掉多余的维度

        # 创建旋转矩阵
        cos_vals = torch.cos(angles)
        sin_vals = torch.sin(angles)

        zeros = torch.zeros_like(cos_vals)
        ones = torch.ones_like(cos_vals)

        # 组装旋转矩阵 [cos, -sin; sin, cos]
        row1 = torch.stack([cos_vals, -sin_vals], dim=1)
        row2 = torch.stack([sin_vals, cos_vals], dim=1)
        rotation_matrices = torch.stack([row1, row2], dim=1)

        return rotation_matrices

    def act(self, a, z):
        """
        使用旋转矩阵作用于表示向量z
        a: 动作（角度），形状为 [batch_size, 1]
        z: 表示向量，形状为 [batch_size, 2]
        返回: 旋转后的向量，形状为 [batch_size, 2]
        """
        R = self.forward(a)
        # 矩阵乘法: R @ z
        return torch.einsum("bij,bj->bi", R, z)


# 简单的自编码器
class SimpleAutoEncoder(nn.Module):
    """
    简单的自编码器，用于编码和解码2D点
    """
    def __init__(self, latent_dim=2):
        super().__init__()
        # 编码器 - 将2D点映射到潜在表示
        self.encoder = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, latent_dim)
        )

        # 解码器 - 将潜在表示映射回2D点
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)


# 简单的HomomorphismVAE
class SimpleHomomorphismVAE(nn.Module):
    """
    简化的HomomorphismVAE，结合了自编码器和群表示
    """
    def __init__(self, latent_dim=2):
        super().__init__()
        self.autoencoder = SimpleAutoEncoder(latent_dim)
        self.group_repr = SimpleRotationRepresentation()

    def forward(self, x1, a):
        """
        前向传播
        x1: 初始观测，形状为 [batch_size, 2]
        a: 动作（角度），形状为 [batch_size, 1]

        返回: 
        - z1: x1的潜在表示
        - x2_pred: 预测的下一个观测
        - z2_pred: 预测的下一个潜在表示
        """
        # 编码初始观测
        z1 = self.autoencoder.encode(x1)

        # 使用群表示作用于潜在表示
        z2_pred = self.group_repr.act(a, z1)

        # 解码得到预测的下一个观测
        x2_pred = self.autoencoder.decode(z2_pred)

        return z1, x2_pred, z2_pred


# 生成简单的旋转数据集
def generate_rotation_dataset(n_samples=1000, radius=1.0):
    """
    生成简单的旋转数据集
    每个样本是一个初始点、一个旋转角度和旋转后的点

    返回: 
    - x1: 初始点，形状为 [n_samples, 2]
    - a: 旋转角度，形状为 [n_samples, 1]
    - x2: 旋转后的点，形状为 [n_samples, 2]
    """
    # 生成随机初始点
    angles = torch.rand(n_samples) * 2 * np.pi
    x1 = torch.stack([radius * torch.cos(angles), radius * torch.sin(angles)], dim=1)

    # 生成随机旋转角度
    a = (torch.rand(n_samples) * 2 * np.pi - np.pi).unsqueeze(1)  # 范围[-π, π]

    # 计算旋转后的点
    cos_vals = torch.cos(a.squeeze())
    sin_vals = torch.sin(a.squeeze())

    x2_1 = x1[:, 0] * cos_vals - x1[:, 1] * sin_vals
    x2_2 = x1[:, 0] * sin_vals + x1[:, 1] * cos_vals
    x2 = torch.stack([x2_1, x2_2], dim=1)

    return x1, a, x2


# 训练函数
def train(model, dataloader, epochs=100, lr=0.001):
    """
    训练HomomorphismVAE模型
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    losses = []

    for epoch in range(epochs):
        epoch_loss = 0.0

        for x1, a, x2 in dataloader:
            optimizer.zero_grad()

            # 前向传播
            _, x2_pred, _ = model(x1, a)

            # 计算损失
            loss = criterion(x2_pred, x2)

            # 反向传播
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}')

    return losses


# 可视化函数
def visualize_results(model, x1, a, x2):
    """
    可视化模型预测结果
    """
    model.eval()
    with torch.no_grad():
        _, x2_pred, _ = model(x1, a)

    # 转换为numpy以便绘图
    x1_np = x1.numpy()
    x2_np = x2.numpy()
    x2_pred_np = x2_pred.numpy()

    plt.figure(figsize=(10, 5))

    # 绘制初始点
    plt.subplot(1, 2, 1)
    plt.scatter(x1_np[:, 0], x1_np[:, 1], c='blue', label='初始点')
    plt.title('初始点')
    plt.axis('equal')
    plt.grid(True)

    # 绘制真实旋转点和预测旋转点
    plt.subplot(1, 2, 2)
    plt.scatter(x2_np[:, 0], x2_np[:, 1], c='green', label='真实旋转点')
    plt.scatter(x2_pred_np[:, 0], x2_pred_np[:, 1], c='red', marker='x', label='预测旋转点')
    plt.title('旋转结果比较')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('rotation_results.png')
    plt.show()


# 主函数
def main():
    print("简化的HomomorphismVAE演示")
    print("========================")

    # 生成数据
    print("生成旋转数据集...")
    x1, a, x2 = generate_rotation_dataset(n_samples=1000)

    # 创建数据加载器
    dataset = TensorDataset(x1, a, x2)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 创建模型
    print("创建HomomorphismVAE模型...")
    model = SimpleHomomorphismVAE(latent_dim=2)

    # 训练模型
    print("训练模型...")
    losses = train(model, dataloader, epochs=100, lr=0.001)

    # 绘制损失曲线
    plt.figure(figsize=(8, 4))
    plt.plot(losses)
    plt.title('训练损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig('training_loss.png')
    plt.show()

    # 可视化结果
    print("可视化结果...")
    # 取一小部分数据进行可视化
    n_vis = 100
    indices = np.random.choice(len(x1), n_vis, replace=False)
    visualize_results(model, x1[indices], a[indices], x2[indices])

    print("演示完成！")
    print("这个简单的演示展示了HomomorphismVAE的核心概念：")
    print("1. 群表示：将动作（旋转角度）转换为可逆矩阵（旋转矩阵）")
    print("2. 自编码器：编码和解码观测（2D点）")
    print("3. 同态映射：在潜在空间中保持群结构（旋转）")


if __name__ == "__main__":
    main()
