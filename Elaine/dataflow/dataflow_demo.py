
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import sys

# 添加项目路径到系统路径
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

# 导入原项目的模块
from displacementae.grouprepr.mlp_representation import MLPRepresentation
from displacementae.grouprepr.varphi import VarPhi
from displacementae.networks.cnn import CNN
from displacementae.networks.transposedcnn import TransposedCNN
from displacementae.networks.autoencoder import AutoEncoder
from displacementae.networks.multistep_autoencoder import MultistepAutoencoder

# 1. 创建示例数据
def create_sample_data():
    # 创建一个简单的2D圆上的点
    theta = np.linspace(0, 2*np.pi, 100)
    x = np.cos(theta)
    y = np.sin(theta)

    # 创建旋转动作 (角度)
    actions = np.array([np.pi/4, np.pi/2, np.pi/4])  # 三个45度旋转

    # 创建初始点
    initial_point = np.array([1.0, 0.0])

    return initial_point, actions

# 2. 可视化函数
def visualize_transformations(initial_point, actions, model):
    fig = plt.figure(figsize=(15, 5))

    # 子图1：原始点和旋转矩阵
    ax1 = fig.add_subplot(131)
    ax1.plot([0, initial_point[0]], [0, initial_point[1]], 'bo-', label='初始点')

    # 绘制单位圆
    theta = np.linspace(0, 2*np.pi, 100)
    ax1.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.3)

    # 应用变换并绘制
    current_point = torch.tensor(initial_point, dtype=torch.float32).unsqueeze(0)
    all_points = [initial_point]

    for i, action in enumerate(actions):
        # 获取变换矩阵
        action_tensor = torch.tensor([action], dtype=torch.float32)
        R = model.grp_morphism(action_tensor).detach().numpy()[0]

        # 应用变换
        current_point = torch.tensor(current_point, dtype=torch.float32)
        transformed_point = model.grp_morphism.act(action_tensor, current_point).detach().numpy()[0]
        all_points.append(transformed_point)

        # 绘制变换后的点
        ax1.plot([0, transformed_point[0]], [0, transformed_point[1]], 'o-', 
                label=f'步骤 {i+1}: 旋转 {action*180/np.pi:.1f}°')

    ax1.set_xlim(-1.5, 1.5)
    ax1.set_ylim(-1.5, 1.5)
    ax1.set_aspect('equal')
    ax1.grid(True)
    ax1.legend()
    ax1.set_title('点在圆上的变换')

    # 子图2：变换矩阵
    ax2 = fig.add_subplot(132)
    matrix_data = []
    for i, action in enumerate(actions):
        action_tensor = torch.tensor([action], dtype=torch.float32)
        R = model.grp_morphism(action_tensor).detach().numpy()[0]
        matrix_data.append(R.flatten())

    matrix_data = np.array(matrix_data)
    im = ax2.imshow(matrix_data, cmap='viridis')
    ax2.set_xticks(np.arange(0, R.shape[1], 1))
    ax2.set_yticks(np.arange(0, len(actions), 1))
    ax2.set_yticklabels([f'步骤 {i+1}' for i in range(len(actions))])
    ax2.set_title('变换矩阵可视化')
    plt.colorbar(im, ax=ax2)

    # 子图3：变换矩阵的复合
    ax3 = fig.add_subplot(133)

    # 计算复合变换
    composite_R = np.eye(2)
    composite_points = [initial_point]
    current_point = initial_point

    for i, action in enumerate(actions):
        action_tensor = torch.tensor([action], dtype=torch.float32)
        R = model.grp_morphism(action_tensor).detach().numpy()[0]
        composite_R = R @ composite_R
        current_point = R @ current_point
        composite_points.append(current_point)

    # 绘制复合变换
    ax3.plot([0, initial_point[0]], [0, initial_point[1]], 'bo-', label='初始点')
    ax3.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.3)

    for i, point in enumerate(composite_points[1:], 1):
        ax3.plot([0, point[0]], [0, point[1]], 'o-', 
                label=f'步骤 {i}: 累积旋转')

    ax3.set_xlim(-1.5, 1.5)
    ax3.set_ylim(-1.5, 1.5)
    ax3.set_aspect('equal')
    ax3.grid(True)
    ax3.legend()
    ax3.set_title('复合变换效果')

    plt.tight_layout()
    plt.savefig('homomorphism_transformations.png')
    plt.show()

# 3. 主函数
def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)

    # 创建模型配置
    class Config:
        def __init__(self):
            # 编码器配置
            self.n_channels = 3
            self.n_filters = 32
            self.strides = [2, 2, 2]
            self.kernel_sizes = [4, 4, 4]
            self.hidden_units = [256]
            self.latent_units = 8
            self.n_transform_units = 8

            # 群表示配置
            self.n_subreps = 1
            self.subrepr_dims = [8]
            self.subrepr_hidden_units = [[64, 64]]
            self.subrepr_activation = 'relu'
            self.subrepr_bias = False
            self.exponential_map = True
            self.regularize_algebra = False

            # 动作配置
            self.n_actions = 1

    config = Config()

    # 创建编码器和解码器
    encoder = CNN(
        shape_in=(64, 64),
        conv_channels=[3, 32, 64, 128],
        kernel_sizes=[4, 4, 4],
        strides=[2, 2, 2],
        linear_channels=[config.latent_units]
    )

    decoder = TransposedCNN(
        shape_out=(64, 64),
        conv_channels=[128, 64, 32, 3],
        kernel_sizes=[4, 4, 4],
        strides=[2, 2, 2],
        linear_channels=[config.latent_units]
    )

    # 创建群表示
    grp_morphism = MLPRepresentation(
        n_action_units=config.n_actions,
        dim_representation=config.subrepr_dims[0],
        hidden_units=config.subrepr_hidden_units[0],
        activation=nn.ReLU() if config.subrepr_activation == 'relu' else nn.Identity(),
        exponential_map=config.exponential_map
    )

    # 创建模型
    model = AutoEncoder(
        encoder=encoder,
        decoder=decoder,
        grp_morphism=grp_morphism,
        n_repr_units=config.subrepr_dims[0],
        variational=False,  # 使用确定性编码器
        intervene=True
    )

    # 创建示例数据
    initial_point, actions = create_sample_data()

    # 训练模型（简化版）
    print("开始训练模型...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # 创建训练数据
    train_data = []
    for _ in range(1000):
        # 随机生成初始点和动作
        theta = np.random.uniform(0, 2*np.pi)
        point = np.array([np.cos(theta), np.sin(theta)])
        action = np.random.uniform(-np.pi/4, np.pi/4)

        # 计算旋转后的点（真实变换）
        rotation_matrix = np.array([
            [np.cos(action), -np.sin(action)],
            [np.sin(action), np.cos(action)]
        ])
        transformed_point = rotation_matrix @ point

        # 将点转换为图像（3通道，64x64）
        image = np.zeros((3, 64, 64))
        x, y = int((point[0] + 1) * 32), int((point[1] + 1) * 32)
        if 0 <= x < 64 and 0 <= y < 64:
            image[:, y-2:y+2, x-2:x+2] = 1.0

        transformed_image = np.zeros((3, 64, 64))
        x, y = int((transformed_point[0] + 1) * 32), int((transformed_point[1] + 1) * 32)
        if 0 <= x < 64 and 0 <= y < 64:
            transformed_image[:, y-2:y+2, x-2:x+2] = 1.0

        train_data.append((image, action, transformed_image))

    # 训练循环
    for epoch in range(100):
        total_loss = 0
        for image, action, target_image in train_data:
            # 转换为张量
            image_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
            action_tensor = torch.tensor([action], dtype=torch.float32)
            target_tensor = torch.tensor(target_image, dtype=torch.float32).unsqueeze(0)

            # 前向传播
            z, _, _ = model.encode(image_tensor)  # encode返回元组，我们只需要第一个元素
            z_transformed = model.grp_morphism.act(action_tensor, z)
            recon_image = model.decoder(z_transformed)

            # 计算损失
            loss = nn.MSELoss()(recon_image, target_tensor)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss/len(train_data):.6f}")

    print("训练完成！")

    # 可视化变换
    print("生成可视化图像...")
    visualize_transformations(initial_point, actions, model)

    # 展示数据流
    print("数据流示例:")
    print("="*50)

    # 创建一个简单的点图像
    point_image = np.zeros((3, 64, 64))
    x, y = int((initial_point[0] + 1) * 32), int((initial_point[1] + 1) * 32)
    point_image[:, y-2:y+2, x-2:x+2] = 1.0

    # 获取初始点的潜在表示
    image_tensor = torch.tensor(point_image, dtype=torch.float32).unsqueeze(0)
    z, _, _ = model.encode(image_tensor)  # encode返回元组，我们只需要第一个元素
    print(f"1. 初始点: {initial_point}")
    print(f"2. 潜在表示: {z.detach().numpy()[0]}")

    # 处理第一个动作
    action = actions[0]
    action_tensor = torch.tensor([action], dtype=torch.float32)

    # φ映射
    phi_action = model.grp_morphism.varphi(action_tensor)
    print(f"3. 原始动作: {action}")
    print(f"4. φ映射后: {phi_action.detach().numpy()[0]}")

    # 矩阵表示
    R = model.grp_morphism(action_tensor)
    print(f"5. 变换矩阵:{R.detach().numpy()[0]}")

    # 应用于潜在表示
    z_transformed = model.grp_morphism.act(action_tensor, z)
    print(f"6. 变换后的潜在表示: {z_transformed.detach().numpy()[0]}")

    # 解码
    recon_image = model.decoder(z_transformed)
    print(f"7. 重构图像形状: {recon_image.shape}")

    # 真实变换（用于对比）
    true_R = np.array([
        [np.cos(action), -np.sin(action)],
        [np.sin(action), np.cos(action)]
    ])
    true_transformed = true_R @ initial_point
    print(f"8. 真实变换后的点: {true_transformed}")

if __name__ == "__main__":
    main()
