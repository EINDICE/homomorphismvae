
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 1. 定义简单的φ (phi) 映射网络
class VarPhi(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)

# 2. 定义简单的群表示网络
class SimpleGroupRepresentation(nn.Module):
    def __init__(self, action_dim, repr_dim, use_exponential=True):
        super().__init__()
        self.action_dim = action_dim
        self.repr_dim = repr_dim
        self.use_exponential = use_exponential

        # φ映射
        self.varphi = VarPhi(action_dim, repr_dim * repr_dim)

    def forward(self, a):
        # 应用φ映射
        a = self.varphi(a)

        # 重塑为矩阵
        batch_size = a.shape[0]
        R = a.reshape(batch_size, self.repr_dim, self.repr_dim)

        # 应用指数映射（可选）
        if self.use_exponential:
            R = torch.matrix_exp(R)

        return R

    def act(self, a, z):
        # 获取表示矩阵
        R = self.forward(a)

        # 应用变换: R @ z
        return torch.einsum("bij,bj->bi", R, z)

# 3. 创建简单的编码器和解码器
class SimpleEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

    def forward(self, x):
        return self.encoder(x)

class SimpleDecoder(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, z):
        return self.decoder(z)

# 4. 创建简单的HomomorphismVAE
class SimpleHomomorphismVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, action_dim, repr_dim):
        super().__init__()
        self.encoder = SimpleEncoder(input_dim, latent_dim)
        self.decoder = SimpleDecoder(latent_dim, input_dim)
        self.group_repr = SimpleGroupRepresentation(action_dim, repr_dim)

    def forward(self, x, actions):
        # 编码
        z = self.encoder(x)

        # 应用群变换
        z_transformed = self.group_repr.act(actions, z)

        # 解码
        x_recon = self.decoder(z_transformed)

        return x_recon, z, z_transformed

# 5. 创建示例数据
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

# 6. 可视化函数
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
        R = model.group_repr(action_tensor).detach().numpy()[0]

        # 应用变换
        current_point = torch.tensor(current_point, dtype=torch.float32)
        transformed_point = model.group_repr.act(action_tensor, current_point).detach().numpy()[0]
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
        R = model.group_repr(action_tensor).detach().numpy()[0]
        matrix_data.append(R.flatten())

    matrix_data = np.array(matrix_data)
    im = ax2.imshow(matrix_data, cmap='viridis')
    ax2.set_xticks(np.arange(0, 4, 1))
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
        R = model.group_repr(action_tensor).detach().numpy()[0]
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

# 7. 主函数
def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)

    # 创建模型
    input_dim = 2      # 2D点
    latent_dim = 4      # 潜在空间维度
    action_dim = 1      # 动作维度（旋转角度）
    repr_dim = 2        # 表示矩阵维度（2x2）

    model = SimpleHomomorphismVAE(input_dim, latent_dim, action_dim, repr_dim)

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

        train_data.append((point, action, transformed_point))

    # 训练循环
    for epoch in range(100):
        total_loss = 0
        for point, action, target_point in train_data:
            # 转换为张量
            point_tensor = torch.tensor(point, dtype=torch.float32).unsqueeze(0)
            action_tensor = torch.tensor([action], dtype=torch.float32)
            target_tensor = torch.tensor(target_point, dtype=torch.float32).unsqueeze(0)

            # 前向传播
            recon_point, _, _ = model(point_tensor, action_tensor)

            # 计算损失
            loss = nn.MSELoss()(recon_point, target_tensor)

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

    # 获取初始点的潜在表示
    point_tensor = torch.tensor(initial_point, dtype=torch.float32).unsqueeze(0)
    z = model.encoder(point_tensor)
    print(f"1. 初始点: {initial_point}")
    print(f"2. 潜在表示: {z.detach().numpy()[0]}")

    # 处理第一个动作
    action = actions[0]
    action_tensor = torch.tensor([action], dtype=torch.float32)

    # φ映射
    phi_action = model.group_repr.varphi(action_tensor)
    print(f"3. 原始动作: {action}")
    print(f"4. φ映射后: {phi_action.detach().numpy()[0]}")

    # 矩阵表示
    R = model.group_repr(action_tensor)
    print(f"5. 变换矩阵:{R.detach().numpy()[0]}")

    # 应用于潜在表示
    z_transformed = model.group_repr.act(action_tensor, z)
    print(f"6. 变换后的潜在表示: {z_transformed.detach().numpy()[0]}")

    # 解码
    recon_point = model.decoder(z_transformed)
    print(f"7. 重构点: {recon_point.detach().numpy()[0]}")

    # 真实变换（用于对比）
    true_R = np.array([
        [np.cos(action), -np.sin(action)],
        [np.sin(action), np.cos(action)]
    ])
    true_transformed = true_R @ initial_point
    print(f"8. 真实变换后的点: {true_transformed}")

if __name__ == "__main__":
    main()
