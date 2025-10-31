
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll, make_moons, make_circles
from sklearn.preprocessing import StandardScaler

class SyntheticDataset(Dataset):
    """合成数据集类"""
    def __init__(self, data_type='swiss_roll', n_samples=1000, noise=0.1, random_state=42):
        self.data_type = data_type
        self.random_state = random_state

        # 生成数据
        if data_type == 'swiss_roll':
            self.X, _ = make_swiss_roll(n_samples=n_samples, noise=noise, random_state=random_state)
            # 只使用前两维
            self.X = self.X[:, :2]
        elif data_type == 'moons':
            self.X, _ = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
        elif data_type == 'circles':
            self.X, _ = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=random_state)
        elif data_type == 'gaussian_mixture':
            np.random.seed(random_state)
            # 生成混合高斯分布
            n_components = 3
            n_per_component = n_samples // n_components
            components = []

            for i in range(n_components):
                mean = np.random.uniform(-5, 5, size=2)
                cov = np.random.uniform(0.5, 1.5) * np.eye(2)
                component = np.random.multivariate_normal(mean, cov, size=n_per_component)
                components.append(component)

            self.X = np.vstack(components)
        else:
            raise ValueError(f"不支持的数据类型: {data_type}")

        # 标准化数据
        self.scaler = StandardScaler()
        self.X = self.scaler.fit_transform(self.X)

        # 转换为PyTorch张量
        self.X = torch.FloatTensor(self.X)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx]

    def get_data(self):
        """返回原始数据（用于可视化）"""
        return self.scaler.inverse_transform(self.X.numpy())

def get_dataloader(data_type='swiss_roll', n_samples=1000, batch_size=32, noise=0.1, random_state=42):
    """创建数据加载器"""
    dataset = SyntheticDataset(data_type, n_samples, noise, random_state)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True), dataset

def visualize_data(data, title='数据分布'):
    """可视化数据分布"""
    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], s=5, alpha=0.6)
    plt.title(title)
    plt.xlabel('特征 1')
    plt.ylabel('特征 2')
    plt.grid(True)
    plt.axis('equal')
    return plt
