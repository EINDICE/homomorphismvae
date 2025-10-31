#!/usr/bin/env python3
"""
进阶HomomorphismVAE演示
=======================

这个演示在简单版本的基础上增加了复杂性：
1. 更复杂的群（平移+旋转）
2. 更复杂的观测（简单图形）
3. 添加变分组件，使其成为真正的VAE

代码与原始项目的对应关系：
- EuclideanMotionRepresentation: 基于displacementae/grouprepr/group_representation.py中的GroupRepresentation基类
- VariationalAutoEncoder: 基于displacementae/networks/autoencoder.py中的AutoEncoder类
- 重参数化技巧: 基于displacementae/networks/variational_utils.py中的reparametrize函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from torch.distributions import Normal, kl_divergence
import math

# 设置随机种子以确保结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 定义更复杂的群表示 - 平移+旋转
# 基于原始项目中的displacementae/grouprepr/group_representation.py (第33-122行)的GroupRepresentation类
class EuclideanMotionRepresentation(nn.Module):
    """
    欧几里得运动群表示，包含平移和旋转
    这是一个更复杂的群表示，结合了平移和旋转

    对应原始项目中的群表示概念，但进行了简化和修改
    """
    def __init__(self, latent_dim=2):
        super().__init__()
        self.latent_dim = latent_dim

        # 用于学习如何将动作参数映射到平移和旋转参数
        self.action_to_params = nn.Sequential(
            nn.Linear(3, 16),  # 输入: [dx, dy, angle]
            nn.ReLU(),
            nn.Linear(16, 3)   # 输出: [dx', dy', angle']
        )

    def forward(self, a):
        """
        将动作参数转换为平移和旋转参数
        a: 动作参数，形状为 [batch_size, 3] (dx, dy, angle)
        返回: 转换后的参数，形状为 [batch_size, 3]
        """
        return self.action_to_params(a)

    def act(self, a, z):
        """
        使用平移和旋转作用于表示向量z
        a: 动作参数，形状为 [batch_size, 3]
        z: 表示向量，形状为 [batch_size, latent_dim]
        返回: 变换后的向量，形状为 [batch_size, latent_dim]
        """
        params = self.forward(a)
        dx = params[:, 0:1]  # 平移x
        dy = params[:, 1:2]  # 平移y
        angle = params[:, 2:3]  # 旋转角度

        # 只对前两个维度进行旋转（假设前两个维度是x,y坐标）
        z_xy = z[:, 0:2]
        z_rest = z[:, 2:] if self.latent_dim > 2 else torch.empty_like(z[:, 0:0])

        # 应用旋转
        cos_vals = torch.cos(angle)
        sin_vals = torch.sin(angle)

        z_rot_x = z_xy[:, 0:1] * cos_vals - z_xy[:, 1:2] * sin_vals
        z_rot_y = z_xy[:, 0:1] * sin_vals + z_xy[:, 1:2] * cos_vals
        z_rotated = torch.cat([z_rot_x, z_rot_y], dim=1)

        # 应用平移
        z_transformed = z_rotated + torch.cat([dx, dy], dim=1)

        # 如果有其他维度，保持不变
        if z_rest.shape[1] > 0:
            z_transformed = torch.cat([z_transformed, z_rest], dim=1)

        return z_transformed


# 变分自编码器
# 基于原始项目中的displacementae/networks/autoencoder.py (第30-103行)的AutoEncoder类
class VariationalAutoEncoder(nn.Module):
    """
    变分自编码器，用于编码和解码简单图形

    对应原始项目中的自编码器实现，但进行了简化和修改
    """
    def __init__(self, input_dim=4, latent_dim=2):
        super().__init__()
        self.latent_dim = latent_dim

        # 编码器 - 将观测映射到潜在分布的参数
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        # 均值和对数方差层
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)

        # 解码器 - 将潜在表示映射回观测
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def encode(self, x):
        """
        编码观测，返回潜在分布的均值和对数方差
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        重参数化技巧
        基于原始项目中的displacementae/networks/variational_utils.py (第27-34行)的reparametrize函数
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """
        解码潜在表示
        """
        return self.decoder(z)

    def forward(self, x):
        """
        前向传播
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


# 进阶HomomorphismVAE
# 基于原始项目中的整体架构，特别是displacementae/networks/autoencoder.py
class AdvancedHomomorphismVAE(nn.Module):
    """
    进阶的HomomorphismVAE，结合了变分自编码器和更复杂的群表示

    对应原始项目中的HomomorphismVAE概念，但进行了简化和修改
    """
    def __init__(self, input_dim=4, latent_dim=2):
        super().__init__()
        self.autoencoder = VariationalAutoEncoder(input_dim, latent_dim)
        self.group_repr = EuclideanMotionRepresentation(latent_dim)

    def forward(self, x1, a):
        """
        前向传播
        x1: 初始观测，形状为 [batch_size, input_dim]
        a: 动作参数，形状为 [batch_size, 3] (dx, dy, angle)

        返回:
        - x2_pred: 预测的下一个观测
        - mu1, logvar1: 第一个观测的分布参数
        - z1: 第一个观测的潜在表示
        - z2_pred: 预测的下一个潜在表示
        """
        # 编码初始观测
        x1_recon, mu1, logvar1 = self.autoencoder(x1)

        # 采样潜在表示
        z1 = self.autoencoder.reparameterize(mu1, logvar1)

        # 使用群表示作用于潜在表示
        z2_pred = self.group_repr.act(a, z1)

        # 解码得到预测的下一个观测
        x2_pred = self.autoencoder.decode(z2_pred)

        return x2_pred, mu1, logvar1, z1, z2_pred


# 生成更复杂的数据集 - 简单图形
def generate_shape_dataset(n_samples=1000, shape_type='rectangle'):
    """
    生成简单图形数据集
    每个样本是一个初始图形、一个动作参数和变换后的图形

    参数:
    - n_samples: 样本数量
    - shape_type: 图形类型，'rectangle' 或 'triangle'

    返回:
    - x1: 初始图形，形状为 [n_samples, 4] (x1, y1, x2, y2)
    - a: 动作参数，形状为 [n_samples, 3] (dx, dy, angle)
    - x2: 变换后的图形，形状为 [n_samples, 4]
    """
    if shape_type == 'rectangle':
        # 生成随机矩形（用两个点表示）
        width = torch.rand(n_samples) * 2 + 0.5  # 宽度在[0.5, 2.5]之间
        height = torch.rand(n_samples) * 2 + 0.5  # 高度在[0.5, 2.5]之间

        # 随机位置
        center_x = (torch.rand(n_samples) - 0.5) * 8  # 中心x在[-4, 4]之间
        center_y = (torch.rand(n_samples) - 0.5) * 8  # 中心y在[-4, 4]之间

        # 计算矩形的两个对角顶点
        x1 = center_x - width/2
        y1 = center_y - height/2
        x2 = center_x + width/2
        y2 = center_y + height/2

        # 组合成图形表示
        shapes = torch.stack([x1, y1, x2, y2], dim=1)

    elif shape_type == 'triangle':
        # 生成随机三角形（用三个点表示，但为了简化，我们只记录两个点）
        # 第一个点
        x1 = (torch.rand(n_samples) - 0.5) * 8
        y1 = (torch.rand(n_samples) - 0.5) * 8

        # 第二个点
        x2 = x1 + (torch.rand(n_samples) - 0.5) * 4
        y2 = y1 + (torch.rand(n_samples) - 0.5) * 4

        # 组合成图形表示
        shapes = torch.stack([x1, y1, x2, y2], dim=1)

    else:
        raise ValueError(f"未知的图形类型: {shape_type}")

    # 生成随机动作参数
    dx = (torch.rand(n_samples) - 0.5) * 4  # 平移x在[-2, 2]之间
    dy = (torch.rand(n_samples) - 0.5) * 4  # 平移y在[-2, 2]之间
    angle = (torch.rand(n_samples) - 0.5) * math.pi  # 旋转角度在[-π/2, π/2]之间

    actions = torch.stack([dx, dy, angle], dim=1)

    # 应用变换
    transformed_shapes = torch.zeros_like(shapes)

    for i in range(n_samples):
        # 提取当前图形和动作
        shape = shapes[i]
        dx_i, dy_i, angle_i = actions[i]

        # 提取两个点
        p1 = shape[0:2]  # (x1, y1)
        p2 = shape[2:4]  # (x2, y2)

        # 应用旋转
        cos_val = math.cos(angle_i)
        sin_val = math.sin(angle_i)

        # 旋转p1
        p1_rot_x = p1[0] * cos_val - p1[1] * sin_val
        p1_rot_y = p1[0] * sin_val + p1[1] * cos_val

        # 旋转p2
        p2_rot_x = p2[0] * cos_val - p2[1] * sin_val
        p2_rot_y = p2[0] * sin_val + p2[1] * cos_val

        # 应用平移
        p1_trans_x = p1_rot_x + dx_i
        p1_trans_y = p1_rot_y + dy_i

        p2_trans_x = p2_rot_x + dx_i
        p2_trans_y = p2_rot_y + dy_i

        # 存储变换后的图形
        transformed_shapes[i] = torch.tensor([p1_trans_x, p1_trans_y, p2_trans_x, p2_trans_y])

    return shapes, actions, transformed_shapes


# 训练函数
def train(model, dataloader, epochs=100, lr=0.001, beta=1.0):
    """
    训练HomomorphismVAE模型
    beta: KL散度的权重
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    reconstruction_loss_fn = nn.MSELoss()

    losses = []
    recon_losses = []
    kl_losses = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_recon_loss = 0.0
        epoch_kl_loss = 0.0

        for x1, a, x2 in dataloader:
            optimizer.zero_grad()

            # 前向传播
            x2_pred, mu1, logvar1, z1, z2_pred = model(x1, a)

            # 计算重构损失
            recon_loss = reconstruction_loss_fn(x2_pred, x2)

            # 计算KL散度
            # 基于原始项目中的displacementae/networks/variational_utils.py (第37-39行)的kl_loss函数
            p = Normal(torch.zeros_like(mu1), torch.ones_like(mu1))
            q = Normal(mu1, torch.exp(0.5 * logvar1))
            kl_loss = kl_divergence(q, p).sum(dim=1).mean()

            # 总损失
            loss = recon_loss + beta * kl_loss

            # 反向传播
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_recon_loss += recon_loss.item()
            epoch_kl_loss += kl_loss.item()

        avg_loss = epoch_loss / len(dataloader)
        avg_recon_loss = epoch_recon_loss / len(dataloader)
        avg_kl_loss = epoch_kl_loss / len(dataloader)

        losses.append(avg_loss)
        recon_losses.append(avg_recon_loss)
        kl_losses.append(avg_kl_loss)

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}, '
                  f'Recon: {avg_recon_loss:.4f}, KL: {avg_kl_loss:.4f}')

    return losses, recon_losses, kl_losses


# 可视化函数
def visualize_results(model, x1, a, x2, shape_type='rectangle'):
    """
    可视化模型预测结果
    """
    model.eval()
    with torch.no_grad():
        x2_pred, _, _, _, _ = model(x1, a)

    # 转换为numpy以便绘图
    x1_np = x1.numpy()
    x2_np = x2.numpy()
    x2_pred_np = x2_pred.numpy()

    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 绘制初始图形
    ax = axes[0, 0]
    for i in range(min(20, len(x1_np))):
        if shape_type == 'rectangle':
            x1_i, y1_i, x2_i, y2_i = x1_np[i]
            width = x2_i - x1_i
            height = y2_i - y1_i
            rect = plt.Rectangle((x1_i, y1_i), width, height, 
                                 fill=False, edgecolor='blue', alpha=0.6)
            ax.add_patch(rect)
        elif shape_type == 'triangle':
            # 简化三角形表示，只画一条线
            x1_i, y1_i, x2_i, y2_i = x1_np[i]
            ax.plot([x1_i, x2_i], [y1_i, y2_i], 'b-', alpha=0.6)

    ax.set_title('初始图形')
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.grid(True)
    ax.set_aspect('equal')

    # 绘制真实变换后的图形
    ax = axes[0, 1]
    for i in range(min(20, len(x2_np))):
        if shape_type == 'rectangle':
            x1_i, y1_i, x2_i, y2_i = x2_np[i]
            width = x2_i - x1_i
            height = y2_i - y1_i
            rect = plt.Rectangle((x1_i, y1_i), width, height, 
                                 fill=False, edgecolor='green', alpha=0.6)
            ax.add_patch(rect)
        elif shape_type == 'triangle':
            x1_i, y1_i, x2_i, y2_i = x2_np[i]
            ax.plot([x1_i, x2_i], [y1_i, y2_i], 'g-', alpha=0.6)

    ax.set_title('真实变换后的图形')
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.grid(True)
    ax.set_aspect('equal')

    # 绘制预测变换后的图形
    ax = axes[1, 0]
    for i in range(min(20, len(x2_pred_np))):
        if shape_type == 'rectangle':
            x1_i, y1_i, x2_i, y2_i = x2_pred_np[i]
            width = x2_i - x1_i
            height = y2_i - y1_i
            rect = plt.Rectangle((x1_i, y1_i), width, height, 
                                 fill=False, edgecolor='red', alpha=0.6)
            ax.add_patch(rect)
        elif shape_type == 'triangle':
            x1_i, y1_i, x2_i, y2_i = x2_pred_np[i]
            ax.plot([x1_i, x2_i], [y1_i, y2_i], 'r-', alpha=0.6)

    ax.set_title('预测变换后的图形')
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.grid(True)
    ax.set_aspect('equal')

    # 绘制误差比较
    ax = axes[1, 1]
    errors = np.mean((x2_np - x2_pred_np)**2, axis=1)
    ax.hist(errors, bins=20, alpha=0.7)
    ax.set_title('预测误差分布')
    ax.set_xlabel('均方误差')
    ax.set_ylabel('频次')
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(f'advanced_hae_results_{shape_type}.png')
    plt.show()


# 可视化潜在空间
def visualize_latent_space(model, x1, a, x2, n_samples=200):
    """
    可视化潜在空间中的变换
    """
    model.eval()
    with torch.no_grad():
        _, mu1, _, z1, z2_pred = model(x1[:n_samples], a[:n_samples])

    # 转换为numpy以便绘图
    mu1_np = mu1.numpy()
    z1_np = z1.numpy()
    z2_pred_np = z2_pred.numpy()

    plt.figure(figsize=(12, 5))

    # 绘制初始潜在表示
    plt.subplot(1, 2, 1)
    plt.scatter(mu1_np[:, 0], mu1_np[:, 1], c='blue', alpha=0.6, label='初始潜在表示')
    plt.title('初始潜在表示')
    plt.xlabel('z1')
    plt.ylabel('z2')
    plt.grid(True)
    plt.legend()

    # 绘制变换后的潜在表示
    plt.subplot(1, 2, 2)
    plt.scatter(z1_np[:, 0], z1_np[:, 1], c='blue', alpha=0.6, label='初始潜在表示')
    plt.scatter(z2_pred_np[:, 0], z2_pred_np[:, 1], c='red', alpha=0.6, label='变换后潜在表示')

    # 绘制变换向量
    for i in range(0, len(z1_np), 5):  # 每5个点画一个箭头
        plt.arrow(z1_np[i, 0], z1_np[i, 1],
                  z2_pred_np[i, 0] - z1_np[i, 0], z2_pred_np[i, 1] - z1_np[i, 1],
                  head_width=0.1, head_length=0.1, fc='k', ec='k', alpha=0.3)

    plt.title('潜在空间中的变换')
    plt.xlabel('z1')
    plt.ylabel('z2')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('latent_space_transform.png')
    plt.show()


# 主函数
def main():
    print("进阶HomomorphismVAE演示")
    print("======================")

    # 选择图形类型
    shape_type = 'rectangle'  # 可以改为 'triangle'

    # 生成数据
    print(f"生成{shape_type}图形数据集...")
    x1, a, x2 = generate_shape_dataset(n_samples=1000, shape_type=shape_type)

    # 创建数据加载器
    dataset = TensorDataset(x1, a, x2)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 创建模型
    print("创建进阶HomomorphismVAE模型...")
    model = AdvancedHomomorphismVAE(input_dim=4, latent_dim=2)

    # 训练模型
    print("训练模型...")
    losses, recon_losses, kl_losses = train(model, dataloader, epochs=100, lr=0.001, beta=0.5)

    # 绘制损失曲线
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(losses)
    plt.title('总损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(recon_losses)
    plt.title('重构损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(kl_losses)
    plt.title('KL散度损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_losses.png')
    plt.show()

    # 可视化结果
    print("可视化结果...")
    # 取一小部分数据进行可视化
    n_vis = 100
    indices = np.random.choice(len(x1), n_vis, replace=False)
    visualize_results(model, x1[indices], a[indices], x2[indices], shape_type)

    # 可视化潜在空间
    print("可视化潜在空间...")
    n_latent = 200
    indices = np.random.choice(len(x1), n_latent, replace=False)
    visualize_latent_space(model, x1[indices], a[indices], x2[indices], n_latent)

    print("演示完成！")
    print("这个进阶演示展示了HomomorphismVAE的更复杂特性：")
    print("1. 更复杂的群表示：结合了平移和旋转的欧几里得运动群")
    print("2. 更复杂的观测：简单图形（矩形或三角形）")
    print("3. 变分组件：使用变分自编码器，引入了概率分布和KL散度")


if __name__ == "__main__":
    main()
    plt.show()


# 可视化潜在空间
def visualize_latent_space(model, x1, a, x2, n_samples=200):
    """
    可视化潜在空间中的变换
    """
    model.eval()
    with torch.no_grad():
        _, mu1, _, z1, z2_pred = model(x1[:n_samples], a[:n_samples])

    # 转换为numpy以便绘图
    mu1_np = mu1.numpy()
    z1_np = z1.numpy()
    z2_pred_np = z2_pred.numpy()

    plt.figure(figsize=(12, 5))

    # 绘制初始潜在表示
    plt.subplot(1, 2, 1)
    plt.scatter(mu1_np[:, 0], mu1_np[:, 1], c='blue', alpha=0.6, label='初始潜在表示')
    plt.title('初始潜在表示')
    plt.xlabel('z1')
    plt.ylabel('z2')
    plt.grid(True)
    plt.legend()

    # 绘制变换后的潜在表示
    plt.subplot(1, 2, 2)
    plt.scatter(z1_np[:, 0], z1_np[:, 1], c='blue', alpha=0.6, label='初始潜在表示')
    plt.scatter(z2_pred_np[:, 0], z2_pred_np[:, 1], c='red', alpha=0.6, label='变换后潜在表示')

    # 绘制变换向量
    for i in range(0, len(z1_np), 5):  # 每5个点画一个箭头
        plt.arrow(z1_np[i, 0], z1_np[i, 1],
                  z2_pred_np[i, 0] - z1_np[i, 0], z2_pred_np[i, 1] - z1_np[i, 1],
                  head_width=0.1, head_length=0.1, fc='k', ec='k', alpha=0.3)

    plt.title('潜在空间中的变换')
    plt.xlabel('z1')
    plt.ylabel('z2')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('latent_space_transform.png')
    plt.show()


# 主函数
def main():
    print("进阶HomomorphismVAE演示")
    print("======================")

    # 选择图形类型
    shape_type = 'rectangle'  # 可以改为 'triangle'

    # 生成数据
    print(f"生成{shape_type}图形数据集...")
    x1, a, x2 = generate_shape_dataset(n_samples=1000, shape_type=shape_type)

    # 创建数据加载器
    dataset = TensorDataset(x1, a, x2)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 创建模型
    print("创建进阶HomomorphismVAE模型...")
    model = AdvancedHomomorphismVAE(input_dim=4, latent_dim=2)

    # 训练模型
    print("训练模型...")
    losses, recon_losses, kl_losses = train(model, dataloader, epochs=100, lr=0.001, beta=0.5)

    # 绘制损失曲线
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(losses)
    plt.title('总损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(recon_losses)
    plt.title('重构损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(kl_losses)
    plt.title('KL散度损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_losses.png')
    plt.show()

    # 可视化结果
    print("可视化结果...")
    # 取一小部分数据进行可视化
    n_vis = 100
    indices = np.random.choice(len(x1), n_vis, replace=False)
    visualize_results(model, x1[indices], a[indices], x2[indices], shape_type)

    # 可视化潜在空间
    print("可视化潜在空间...")
    n_latent = 200
    indices = np.random.choice(len(x1), n_latent, replace=False)
    visualize_latent_space(model, x1[indices], a[indices], x2[indices], n_latent)

    print("演示完成！")
    print("这个进阶演示展示了HomomorphismVAE的更复杂特性：")
    print("1. 更复杂的群表示：结合了平移和旋转的欧几里得运动群")
    print("2. 更复杂的观测：简单图形（矩形或三角形）")
    print("3. 变分组件：使用变分自编码器，引入了概率分布和KL散度")


if __name__ == "__main__":
    main()
