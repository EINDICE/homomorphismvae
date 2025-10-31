# 基于原始项目的HomomorphismVAE类
class ProjectBasedHomomorphismVAE(nn.Module):
    """
    基于原始项目中的整体架构，特别是displacementae/networks/autoencoder.py
    """
    def __init__(self, latent_dim=16):
        super().__init__()
        self.autoencoder = DspritesAutoEncoder(latent_dim)
        self.group_repr = DSpritesGroupRepresentation(latent_dim)

    def forward(self, x1, a):
        """
        前向传播
        x1: 初始图像，形状为 [batch_size, 1, 64, 64]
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


# 训练函数
def train(model, dataloader, epochs=50, lr=0.001, beta=1.0):
    """
    训练HomomorphismVAE模型
    基于原始项目中的displacementae/homomorphism/train_utils.py中的训练逻辑
    beta: KL散度的权重
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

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
            # 基于原始项目中的displacementae/homomorphism/train_utils.py (第127-138行)的重构损失计算
            bce_loss_elementwise = F.binary_cross_entropy(
                x2_pred.view(x2.size(0), -1), 
                x2.view(x2.size(0), -1), 
                reduction='none')
            bce_loss = bce_loss_elementwise.sum() / x1.size(0)

            # 计算KL散度
            # 基于原始项目中的displacementae/networks/variational_utils.py (第37-39行)的kl_loss函数
            kl_loss = 0.5 * torch.sum(
                torch.exp(logvar1) + mu1**2 - 1. - logvar1) / x1.size(0)

            # 总损失
            # 基于原始项目中的displacementae/homomorphism/train_utils.py (第140-143行)的损失计算
            total_loss = bce_loss + beta * kl_loss

            # 反向传播
            total_loss.backward()
            optimizer.step()

            epoch_loss += total_loss.item()
            epoch_recon_loss += bce_loss.item()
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
        # 绘制初始图像
        axes[i, 0].imshow(x1_np[i], cmap='gray')
        axes[i, 0].set_title('初始图像')
        axes[i, 0].axis('off')

        # 绘制真实旋转后的图像
        axes[i, 1].imshow(x2_np[i], cmap='gray')
        axes[i, 1].set_title(f'真实旋转 ({a[i].item():.2f} rad)')
        axes[i, 1].axis('off')

        # 绘制预测旋转后的图像
        axes[i, 2].imshow(x2_pred_np[i], cmap='gray')
        axes[i, 2].set_title('预测旋转')
        axes[i, 2].axis('off')

    plt.tight_layout()
    plt.savefig('project_based_hae_results.png')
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

    # 对变换后的潜在表示进行相同的PCA变换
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
    for i in range(0, len(z1_2d), 5):  # 每5个点画一个箭头
        plt.arrow(z1_2d[i, 0], z1_2d[i, 1],
                  z2_2d[i, 0] - z1_2d[i, 0], z2_2d[i, 1] - z1_2d[i, 1],
                  head_width=0.1, head_length=0.1, fc='k', ec='k', alpha=0.3)

    plt.title('潜在空间中的变换 (PCA)')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('project_based_latent_space.png')
    plt.show()


# 主函数
def main():
    print("基于原始项目数据和思路的HomomorphismVAE演示")
    print("========================================")

    # 创建数据集
    print("创建DSprites数据集...")
    dataset = DspritesDataset(root="./data")

    # 获取转换数据
    print("获取转换数据...")
    x1, a, x2 = dataset.get_transition_data(n_samples=1000)

    # 创建数据加载器
    dataloader = DataLoader(TensorDataset(x1, a, x2), batch_size=32, shuffle=True)

    # 创建模型
    print("创建基于原始项目的HomomorphismVAE模型...")
    model = ProjectBasedHomomorphismVAE(latent_dim=16)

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
    plt.savefig('project_based_training_losses.png')
    plt.show()

    # 可视化结果
    print("可视化结果...")
    visualize_results(model, x1, a, x2, n_samples=10)

    # 可视化潜在空间
    print("可视化潜在空间...")
    visualize_latent_space(model, x1, a, n_samples=200)

    print("演示完成！")
    print("这个演示展示了基于原始项目的HomomorphismVAE：")
    print("1. 使用DSprites数据集（或合成数据）")
    print("2. 实现了旋转群表示")
    print("3. 使用CNN编码器和解码器处理图像")
    print("4. 在潜在空间中保持群结构")
    print("5. 使用与原始项目相似的训练流程和损失计算")


if __name__ == "__main__":
    main()
