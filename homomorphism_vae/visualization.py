
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def visualize_swiss_roll(X, color=None, title='瑞士卷数据集'):
    """可视化瑞士卷数据集"""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    if color is None:
        color = X[:, 0] + X[:, 1]  # 使用坐标之和作为颜色

    scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=color, cmap='viridis', s=5)
    plt.colorbar(scatter, ax=ax, label='颜色映射')

    ax.set_title(title)
    ax.set_xlabel('特征 1')
    ax.set_ylabel('特征 2')
    ax.set_zlabel('特征 3')

    return fig

def visualize_2d_data(X, color=None, title='二维数据分布'):
    """可视化二维数据"""
    plt.figure(figsize=(8, 6))

    if color is None:
        color = np.arange(len(X))

    scatter = plt.scatter(X[:, 0], X[:, 1], c=color, cmap='viridis', s=5, alpha=0.6)
    plt.colorbar(scatter, label='颜色映射')

    plt.title(title)
    plt.xlabel('特征 1')
    plt.ylabel('特征 2')
    plt.grid(True)
    plt.axis('equal')

    return plt

def visualize_latent_transformation(model, dataloader, device='cpu', n_samples=1000):
    """可视化潜在空间中的群变换"""
    model.to(device)
    model.eval()

    # 收集潜在表示
    z_list = []
    z_transformed_list = []

    with torch.no_grad():
        for i, data in enumerate(dataloader):
            if i * dataloader.batch_size >= n_samples:
                break

            data = data.to(device)
            _, _, _, z, z_transformed = model(data)

            z_list.append(z.cpu().numpy())
            z_transformed_list.append(z_transformed.cpu().numpy())

    # 合并潜在表示
    z = np.vstack(z_list)
    z_transformed = np.vstack(z_transformed_list)

    # 绘制潜在空间变换
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 原始潜在空间
    scatter1 = axes[0].scatter(z[:, 0], z[:, 1], s=5, alpha=0.6, c=np.arange(len(z)), cmap='viridis')
    axes[0].set_title('原始潜在空间')
    axes[0].set_xlabel('潜在维度 1')
    axes[0].set_ylabel('潜在维度 2')
    axes[0].grid(True)
    plt.colorbar(scatter1, ax=axes[0])

    # 变换后的潜在空间
    scatter2 = axes[1].scatter(z_transformed[:, 0], z_transformed[:, 1], s=5, alpha=0.6, c=np.arange(len(z)), cmap='viridis')
    axes[1].set_title('变换后的潜在空间')
    axes[1].set_xlabel('潜在维度 1')
    axes[1].set_ylabel('潜在维度 2')
    axes[1].grid(True)
    plt.colorbar(scatter2, ax=axes[1])

    # 变换向量场
    # 创建网格
    grid_points = 20
    x_min, x_max = z[:, 0].min() - 0.5, z[:, 0].max() + 0.5
    y_min, y_max = z[:, 1].min() - 0.5, z[:, 1].max() + 0.5

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_points),
                          np.linspace(y_min, y_max, grid_points))

    # 在网格点上计算变换
    grid_z = np.c_[xx.ravel(), yy.ravel()]
    with torch.no_grad():
        grid_z_tensor = torch.FloatTensor(grid_z).to(device)
        grid_z_transformed_tensor = model.transform(grid_z_tensor)
        grid_z_transformed = grid_z_transformed_tensor.cpu().numpy()

    # 计算变换向量
    dx = grid_z_transformed[:, 0] - grid_z[:, 0]
    dy = grid_z_transformed[:, 1] - grid_z[:, 1]

    # 绘制向量场
    axes[2].quiver(grid_z[:, 0], grid_z[:, 1], dx, dy, scale=20, alpha=0.6)
    axes[2].set_title('群变换向量场')
    axes[2].set_xlabel('潜在维度 1')
    axes[2].set_ylabel('潜在维度 2')
    axes[2].grid(True)

    plt.tight_layout()
    return fig

def plot_training_curves(train_losses, title='训练曲线'):
    """绘制训练曲线"""
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses)
    plt.title(title)
    plt.xlabel('轮次')
    plt.ylabel('损失')
    plt.grid(True)
    return plt

def visualize_reconstruction_comparison(model, dataloader, dataset, device='cpu', n_samples=100):
    """可视化原始数据与重建数据的对比"""
    model.to(device)
    model.eval()

    # 获取原始数据
    X_original = dataset.get_data()[:n_samples]

    # 获取重建数据
    recon_X_list = []
    with torch.no_grad():
        for i, data in enumerate(dataloader):
            if i * dataloader.batch_size >= n_samples:
                break

            data = data.to(device)
            recon_data, _, _, _, _ = model(data)
            recon_X_list.append(recon_data.cpu().numpy())

    recon_X = np.vstack(recon_X_list)[:n_samples]
    # 反标准化重建数据
    recon_X = dataset.scaler.inverse_transform(recon_X)

    # 绘制对比图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 原始数据
    axes[0].scatter(X_original[:, 0], X_original[:, 1], s=5, alpha=0.6)
    axes[0].set_title('原始数据')
    axes[0].set_xlabel('特征 1')
    axes[0].set_ylabel('特征 2')
    axes[0].grid(True)
    axes[0].axis('equal')

    # 重建数据
    axes[1].scatter(recon_X[:, 0], recon_X[:, 1], s=5, alpha=0.6)
    axes[1].set_title('重建数据')
    axes[1].set_xlabel('特征 1')
    axes[1].set_ylabel('特征 2')
    axes[1].grid(True)
    axes[1].axis('equal')

    plt.tight_layout()
    return fig
