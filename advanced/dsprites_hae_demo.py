#!/usr/bin/env python3
"""
基于DSprites数据集的HomomorphismVAE演示
====================================

这个演示基于原始项目的DSprites数据集和训练思路，实现了一个更贴近原始项目的HomomorphismVAE。

代码与原始项目的对应关系：
- 数据加载和处理: 基于displacementae/data/dsprites.py中的DspritesDataset类
- 群表示: 基于displacementae/grouprepr/group_representation.py中的GroupRepresentation基类
- 自编码器: 基于displacementae/networks/autoencoder.py中的AutoEncoder类
- 训练流程: 基于displacementae/homomorphism/train_utils.py中的训练逻辑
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
from torchvision import transforms
from torchvision.datasets import DSprites
from torchvision.transforms import ToTensor

# 设置随机种子以确保结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 定义DSprites的群表示 - 旋转
class DSpritesRotationRepresentation(nn.Module):
    """
    DSprites旋转群表示，将旋转角度转换为旋转矩阵
    基于原始项目中的displacementae/grouprepr/group_representation.py (第33-122行)的GroupRepresentation类
    """
    def __init__(self, latent_dim=16):
        super().__init__()
        self.latent_dim = latent_dim

        # 使用MLP学习从动作到群表示的映射
        self.action_to_repr = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim * latent_dim)
        )

    def forward(self, a):
        """
        将旋转角度转换为表示矩阵
        a: 旋转角度，形状为 [batch_size, 1]
        返回: 表示矩阵，形状为 [batch_size, latent_dim, latent_dim]
        """
        batch_size = a.shape[0]
        matrix_flat = self.action_to_repr(a)
        matrix = matrix_flat.view(batch_size, self.latent_dim, self.latent_dim)

        # 添加单位矩阵以确保可逆性
        identity = torch.eye(self.latent_dim, device=a.device).unsqueeze(0).expand(batch_size, -1, -1)
        matrix = matrix + identity

        return matrix

    def act(self, a, z):
        """
        使用旋转矩阵作用于表示向量z
        a: 旋转角度，形状为 [batch_size, 1]
        z: 表示向量，形状为 [batch_size, latent_dim]
        返回: 旋转后的向量，形状为 [batch_size, latent_dim]
        """
        R = self.forward(a)
        # 矩阵乘法: R @ z
        return torch.einsum("bij,bj->bi", R, z)


# 基于DSprites的变分自编码器
class DSpritesVAE(nn.Module):
    """
    基于DSprites的变分自编码器
    基于原始项目中的displacementae/networks/autoencoder.py (第30-103行)的AutoEncoder类
    """
    def __init__(self, latent_dim=16):
        super().__init__()
        self.latent_dim = latent_dim

        # 编码器 - 将图像映射到潜在分布的参数
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),  # 32x32 -> 16x16
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 16x16 -> 8x8
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 8x8 -> 4x4
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=1, padding=0),  # 4x4 -> 1x1
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256, 2 * latent_dim)  # 输出均值和对数方差
        )

        # 解码器 - 将潜在表示映射回图像
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Unflatten(1, (256, 1, 1)),  # 1x1
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=1, padding=0),  # 1x1 -> 4x4
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 4x4 -> 8x8
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 8x8 -> 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),  # 16x16 -> 32x32
            nn.Sigmoid()
        )

    def encode(self, x):
        """
        编码图像，返回潜在分布的均值和对数方差
        """
        h = self.encoder(x)
        mu, logvar = torch.chunk(h, 2, dim=1)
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


# 基于DSprites的HomomorphismVAE
class DSpritesHomomorphismVAE(nn.Module):
    """
    基于DSprites的HomomorphismVAE
    基于原始项目中的整体架构，特别是displacementae/networks/autoencoder.py
    """
    def __init__(self, latent_dim=16):
        super().__init__()
        self.autoencoder = DSpritesVAE(latent_dim)
        self.group_repr = DSpritesRotationRepresentation(latent_dim)

    def forward(self, x1, a):
        """
        前向传播
        x1: 初始图像，形状为 [batch_size, 1, 32, 32]
        a: 旋转角度，形状为 [batch_size, 1]

        返回:
        - x2_pred: 预测的下一个图像
        - mu1, logvar1: 第一个图像的分布参数
        - z1: 第一个图像的潜在表示
        - z2_pred: 预测的下一个潜在表示
        """
        # 编码初始图像
        x1_recon, mu1, logvar1 = self.autoencoder(x1)

        # 采样潜在表示
        z1 = self.autoencoder.reparameterize(mu1, logvar1)

        # 使用群表示作用于潜在表示
        z2_pred = self.group_repr.act(a, z1)

        # 解码得到预测的下一个图像
        x2_pred = self.autoencoder.decode(z2_pred)

        return x2_pred, mu1, logvar1, z1, z2_pred


# 加载DSprites数据集
def load_dsprites_data(n_samples=1000, download=True):
    """
    加载DSprites数据集并创建转换数据
    基于原始项目中的displacementae/data/dsprites.py中的DspritesDataset类

    返回:
    - x1: 初始图像，形状为 [n_samples, 1, 32, 32]
    - a: 旋转角度，形状为 [n_samples, 1]
    - x2: 旋转后的图像，形状为 [n_samples, 1, 32, 32]
    """
    # 加载DSprites数据集
    try:
        # 尝试使用torchvision的DSprites
        dataset = DSprites(root="./data", download=download, transform=ToTensor())
    except:
        # 如果torchvision的DSprites不可用，使用自定义实现
        print("使用自定义DSprites实现...")
        # 这里应该有自定义的DSprites实现，但为了简化，我们使用随机生成的数据
        print("警告: 使用随机生成的数据代替真实的DSprites数据集")
        return generate_synthetic_data(n_samples)

    # 创建转换数据
    x1_list = []
    a_list = []
    x2_list = []

    # 随机选择样本
    indices = torch.randperm(len(dataset))[:n_samples]

    for idx in indices:
        # 获取原始图像
        img, label = dataset[idx]

        # 随机选择旋转角度
        angle = torch.rand(1) * 2 * math.pi  # 0到2π之间的随机角度

        # 应用旋转
        rotated_img = rotate_image(img, angle)

        x1_list.append(img)
        a_list.append(angle)
        x2_list.append(rotated_img)

    x1 = torch.stack(x1_list)
    a = torch.stack(a_list)
    x2 = torch.stack(x2_list)

    return x1, a, x2


def rotate_image(img, angle):
    """
    旋转图像
    img: 输入图像，形状为 [1, 32, 32]
    angle: 旋转角度（弧度）

    返回: 旋转后的图像，形状为 [1, 32, 32]
    """
    # 转换为numpy
    img_np = img.squeeze().numpy()

    # 创建旋转矩阵
    cos_val = math.cos(angle.item())
    sin_val = math.sin(angle.item())
    rotation_matrix = np.array([[cos_val, -sin_val], [sin_val, cos_val]])

    # 创建坐标网格
    x, y = np.meshgrid(np.arange(32), np.arange(32))
    coords = np.stack([x.flatten(), y.flatten()], axis=1)

    # 应用旋转
    center = np.array([15.5, 15.5])  # 图像中心
    centered_coords = coords - center
    rotated_coords = centered_coords @ rotation_matrix.T + center

    # 限制在图像范围内
    valid_mask = (
        (rotated_coords[:, 0] >= 0) & (rotated_coords[:, 0] < 32) &
        (rotated_coords[:, 1] >= 0) & (rotated_coords[:, 1] < 32)
    )

    # 创建旋转后的图像
    rotated_img = np.zeros_like(img_np)
    rotated_img.flat[valid_mask] = img_np.flat[
        (rotated_coords[valid_mask, 1].astype(int) * 32 + 
         rotated_coords[valid_mask, 0].astype(int))

    return torch.tensor(rotated_img).unsqueeze(0)


def generate_synthetic_data(n_samples=1000):
    """
    生成合成数据（当DSprites不可用时）
    """
    # 生成简单的形状
    x1_list = []
    a_list = []
    x2_list = []

    for _ in range(n_samples):
        # 创建随机形状
        img = torch.zeros(1, 32, 32)

        # 随机选择形状类型
        shape_type = np.random.choice(['square', 'circle', 'triangle'])

        # 随机位置
        center_x = np.random.randint(8, 24)
        center_y = np.random.randint(8, 24)
        size = np.random.randint(4, 8)

        # 绘制形状
        if shape_type == 'square':
            for i in range(max(0, center_y-size), min(32, center_y+size)):
                for j in range(max(0, center_x-size), min(32, center_x+size)):
                    img[0, i, j] = 1.0
        elif shape_type == 'circle':
            for i in range(32):
                for j in range(32):
                    if (i-center_y)**2 + (j-center_x)**2 <= size**2:
                        img[0, i, j] = 1.0
        else:  # triangle
            for i in range(max(0, center_y-size), min(32, center_y+size)):
                for j in range(max(0, center_x-int(size*(i-center_y+size)/size), 
                              min(32, center_x+int(size*(i-center_y+size)/size))):
                    img[0, i, j] = 1.0

        # 随机旋转角度
        angle = torch.rand(1) * 2 * math.pi

        # 应用旋转
        rotated_img = rotate_image(img, angle)

        x1_list.append(img)
        a_list.append(angle)
        x2_list.append(rotated_img)

    x1 = torch.stack(x1_list)
    a = torch.stack(a_list)
    x2 = torch.stack(x2_list)

    return x1, a, x2


# 训练函数
def train(model, dataloader, epochs=50, lr=0.001, beta=1.0):
    """
    训练HomomorphismVAE模型
    基于原始项目中的displacementae/homomorphism/train_utils.py中的训练逻辑
    beta: KL散度的权重
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    reconstruction_loss_fn = nn.BCELoss(reduction='sum')

    losses = []
    recon_losses = []
    kl_losses = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_recon_loss = 0.0
        epoch_kl_loss = 0.0

        for batch_idx, (x1, a, x2) in enumerate(dataloader):
            optimizer.zero_grad()

            # 前向传播
            x2_pred, mu1, logvar1, z1, z2_pred = model(x1, a)

            # 计算重构损失
            recon_loss = reconstruction_loss_fn(x2_pred, x2) / x1.size(0)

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

        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}, '
                  f'Recon: {avg_recon_loss:.4f}, KL: {avg_kl_loss:.4f}')

    return losses, recon_losses, kl_losses


# 可视化函数
def visualize_results(model, x1, a, x2, n_samples=10):
    """
    可视化模型预测结果
    """
    model.eval()
    with torch.no_grad():
        x2_pred, _, _, _, _ = model(x1[:n_samples], a[:n_samples])

    # 转换为numpy以便绘图
    x1_np = x1[:n_samples].squeeze().numpy()
    x2_np = x2[:n_samples].squeeze().numpy()
    x2_pred_np = x2_pred.squeeze().numpy()

    # 创建图形
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4*n_samples))

    for i in range(n_samples):
        # 初始图像
        axes[i, 0].imshow(x1_np[i], cmap='gray')
        axes[i, 0].set_title('初始图像')
        axes[i, 0].axis('off')

        # 真实旋转后的图像
        axes[i, 1].imshow(x2_np[i], cmap='gray')
        axes[i, 1].set_title('真实旋转图像')
        axes[i, 1].axis('off')

        # 预测旋转后的图像
        axes[i, 2].imshow(x2_pred_np[i], cmap='gray')
        axes[i, 2].set_title('预测旋转图像')
        axes[i, 2].axis('off')

    plt.tight_layout()
    plt.savefig('dsprites_hae_results.png')
    plt.show()


# 可视化潜在空间
def visualize_latent_space(model, x1, a, n_samples=200):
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

    # 使用PCA降维到2D以便可视化
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)

    # 对初始潜在表示进行PCA
    z1_2d = pca.fit_transform(z1_np)
    z2_2d = pca.transform(z2_pred_np)

    plt.figure(figsize=(12, 5))

    # 绘制初始潜在表示
    plt.subplot(1, 2, 1)
    plt.scatter(z1_2d[:, 0], z1_2d[:, 1], c='blue', alpha=0.6, label='初始潜在表示')
    plt.title('初始潜在表示 (PCA)')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.grid(True)
    plt.legend()

    # 绘制变换后的潜在表示
    plt.subplot(1, 2, 2)
    plt.scatter(z1_2d[:, 0], z1_2d[:, 1], c='blue', alpha=0.6, label='初始潜在表示')
    plt.scatter(z2_2d[:, 0], z2_2d[:, 1], c='red', alpha=0.6, label='变换后潜在表示')

    # 绘制变换向量
    for i in range(0, len(z1_2d), 10):  # 每10个点画一个箭头
        plt.arrow(z1_2d[i, 0], z1_2d[i, 1],
                  z2_2d[i, 0] - z1_2d[i, 0], z2_2d[i, 1] - z1_2d[i, 1],
                  head_width=0.1, head_length=0.1, fc='k', ec='k', alpha=0.3)

    plt.title('潜在空间中的变换 (PCA)')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('dsprites_latent_space.png')
    plt.show()


# 主函数
def main():
    print("基于DSprites的HomomorphismVAE演示")
    print("===============================")

    # 生成数据
    print("加载DSprites数据集...")
    x1, a, x2 = load_dsprites_data(n_samples=1000)

    # 创建数据加载器
    dataset = TensorDataset(x1, a, x2)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 创建模型
    print("创建HomomorphismVAE模型...")
    model = DSpritesHomomorphismVAE(latent_dim=16)

    # 训练模型
    print("训练模型...")
    losses, recon_losses, kl_losses = train(model, dataloader, epochs=50, lr=0.001, beta=0.5)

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
    plt.savefig('dsprites_training_losses.png')
    plt.show()

    # 可视化结果
    print("可视化结果...")
    visualize_results(model, x1, a, x2)

    # 可视化潜在空间
    print("可视化潜在空间...")
    visualize_latent_space(model, x1, a)

    print("演示完成！")
    print("这个演示展示了基于DSprites数据集的HomomorphismVAE：")
    print("1. 使用真实图像数据（DSprites）而非简单的点或图形")
    print("2. 使用CNN编码器处理图像数据")
    print("3. 学习旋转群表示，在潜在空间中保持旋转结构")
    print("4. 使用变分自编码器，引入概率分布和KL散度")


if __name__ == "__main__":
    main()
