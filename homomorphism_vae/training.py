
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from homomorphism_vae.models import HomomorphismVAE

def train(model, dataloader, epochs=100, lr=1e-3, device='cpu'):
    """训练模型"""
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()

    # 记录训练损失
    train_losses = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx, data in enumerate(dataloader):
            data = data.to(device)

            # 前向传播
            optimizer.zero_grad()
            recon_batch, mu, logvar, z, z_transformed = model(data)

            # 计算损失
            loss = model.loss_function(recon_batch, data, mu, logvar)

            # 反向传播
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        # 计算平均损失
        avg_loss = epoch_loss / len(dataloader.dataset)
        train_losses.append(avg_loss)

        # 打印训练进度
        if epoch % 10 == 0:
            print(f'Epoch {epoch}, Loss: {avg_loss:.4f}')

    return train_losses

def evaluate(model, dataloader, device='cpu'):
    """评估模型"""
    model.to(device)
    model.eval()

    total_loss = 0.0
    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            recon_batch, mu, logvar, _, _ = model(data)
            loss = model.loss_function(recon_batch, data, mu, logvar)
            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader.dataset)
    print(f'评估损失: {avg_loss:.4f}')
    return avg_loss

def visualize_latent_space(model, dataloader, device='cpu', n_samples=500):
    """可视化潜在空间"""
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

    # 绘制潜在空间
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 原始潜在空间
    axes[0].scatter(z[:, 0], z[:, 1], s=5, alpha=0.6)
    axes[0].set_title('原始潜在空间')
    axes[0].set_xlabel('潜在维度 1')
    axes[0].set_ylabel('潜在维度 2')
    axes[0].grid(True)

    # 变换后的潜在空间
    axes[1].scatter(z_transformed[:, 0], z_transformed[:, 1], s=5, alpha=0.6)
    axes[1].set_title('变换后的潜在空间')
    axes[1].set_xlabel('潜在维度 1')
    axes[1].set_ylabel('潜在维度 2')
    axes[1].grid(True)

    plt.tight_layout()
    return fig

def visualize_reconstruction(model, dataloader, device='cpu', n_samples=10):
    """可视化重建效果"""
    model.to(device)
    model.eval()

    # 获取一批数据
    data_iter = iter(dataloader)
    data = next(data_iter)[:n_samples].to(device)

    with torch.no_grad():
        recon_data, _, _, _, _ = model(data)

    # 转换为numpy用于绘图
    data_np = data.cpu().numpy()
    recon_data_np = recon_data.cpu().numpy()

    # 绘制原始数据和重建数据
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 原始数据
    axes[0].scatter(data_np[:, 0], data_np[:, 1], s=20, alpha=0.8, label='原始数据')
    axes[0].set_title('原始数据')
    axes[0].set_xlabel('特征 1')
    axes[0].set_ylabel('特征 2')
    axes[0].grid(True)
    axes[0].legend()

    # 重建数据
    axes[1].scatter(recon_data_np[:, 0], recon_data_np[:, 1], s=20, alpha=0.8, label='重建数据')
    axes[1].set_title('重建数据')
    axes[1].set_xlabel('特征 1')
    axes[1].set_ylabel('特征 2')
    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()
    return fig
