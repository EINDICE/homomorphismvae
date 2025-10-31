
import torch
import matplotlib.pyplot as plt
from homomorphism_vae.data import get_dataloader
from homomorphism_vae.models import HomomorphismVAE
from homomorphism_vae.training import train
from homomorphism_vae.visualization import (
    visualize_2d_data, 
    visualize_latent_transformation,
    plot_training_curves,
    visualize_reconstruction_comparison
)

def run_demo(data_type='swiss_roll', group_type='rotation', epochs=100):
    """运行同态变分自编码器演示"""

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 创建数据加载器
    dataloader, dataset = get_dataloader(
        data_type=data_type,
        n_samples=1000,
        batch_size=32,
        noise=0.1,
        random_state=42
    )

    # 创建模型
    model = HomomorphismVAE(
        input_dim=2,  # 二维输入
        hidden_dims=[64, 32],  # 隐藏层维度
        latent_dim=2,  # 潜在空间维度
        group_type=group_type
    )

    # 可视化原始数据
    X = dataset.get_data()
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], s=5, alpha=0.6)
    plt.title(f'{data_type} 数据集')
    plt.xlabel('特征 1')
    plt.ylabel('特征 2')
    plt.grid(True)
    plt.axis('equal')
    plt.show()

    # 训练模型
    print("开始训练模型...")
    train_losses = train(
        model, 
        dataloader, 
        epochs=epochs,
        lr=1e-3,
        device=device
    )

    # 可视化训练曲线
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses)
    plt.title('训练曲线')
    plt.xlabel('轮次')
    plt.ylabel('损失')
    plt.grid(True)
    plt.show()

    # 可视化潜在空间变换
    visualize_latent_transformation(model, dataloader, device=device)
    plt.show()

    # 可视化重建效果
    visualize_reconstruction_comparison(model, dataloader, dataset, device=device)
    plt.show()

    return model

if __name__ == "__main__":
    # 运行演示
    model = run_demo(data_type='swiss_roll', group_type='rotation', epochs=100)
