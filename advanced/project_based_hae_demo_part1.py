#!/usr/bin/env python3
"""
基于原始项目数据和思路的HomomorphismVAE演示
=========================================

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
import os
import h5py
from typing import Tuple, List
from PIL import Image
import random

# 设置随机种子以确保结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 定义DSprites的潜在变量索引
class LatentIdx:
    COLOR = 0
    SHAPE = 1
    SCALE = 2
    ORIENT = 3
    POSX = 4
    POSY = 5

LATENT_NAMES = ['color', 'shape', 'scale', 'orientation', 'pos_x', 'pos_y']

# 基于原始项目的DSprites数据集类
class DspritesDataset:
    """
    基于原始项目中的displacementae/data/dsprites.py中的DspritesDataset类
    """
    def __init__(self, root="./data", rseed=42, fixed_in_sampling=[], fixed_values=[],
                 fixed_in_action=[], n_transitions=1, action_range=[-1, 1],
                 num_train=200, num_val=30, cyclic_trans=False,
                 dist='uniform', return_integer_actions=False,
                 rotate_actions=0, normalize_actions=True):
        self.root = root
        self.rseed = rseed
        self.fixed_in_sampling = fixed_in_sampling
        self.fixed_values = fixed_values
        self.fixed_in_action = fixed_in_action
        self.n_transitions = n_transitions
        self.action_range = action_range
        self.num_train = num_train
        self.num_val = num_val
        self.cyclic_trans = cyclic_trans
        self.dist = dist
        self.return_integer_actions = return_integer_actions
        self.rotate_actions = rotate_actions
        self.normalize_actions = normalize_actions

        # 设置随机种子
        if rseed is not None:
            torch.manual_seed(rseed)
            np.random.seed(rseed)
            random.seed(rseed)

        # 尝试加载DSprites数据集
        dataset_path = os.path.join(root, "dsprites_ndarray_co1sh3sc6or40x32_nck64.hdf5")
        if not os.path.exists(dataset_path):
            print(f"警告: DSprites数据集未找到于 {dataset_path}")
            print("将使用合成数据代替")
            self.use_synthetic = True
        else:
            print(f"加载DSprites数据集从 {dataset_path}")
            self.use_synthetic = False
            self._load_dsprites(dataset_path)

    def _load_dsprites(self, dataset_path):
        """加载DSprites数据集"""
        with h5py.File(dataset_path, 'r') as dataset:
            self.imgs = dataset['imgs'][()]
            self.latents_values = dataset['latents']['values'][()]
            self.latents_classes = dataset['latents']['classes'][()]
            self.metadata = dict(dataset['metadata'][()])

        self.latents_sizes = self.metadata['latents_sizes']
        self.latents_bases = self.metadata['latents_bases']

        # 获取所有可能的潜在值
        self.latent_possible_values = []
        for i in range(len(self.latents_sizes)):
            values = np.arange(self.latents_sizes[i])
            self.latent_possible_values.append(values)

    def __len__(self):
        """返回数据集大小"""
        if self.use_synthetic:
            return 1000  # 合成数据集大小
        else:
            return len(self.imgs)

    def __getitem__(self, idx):
        """获取单个数据项"""
        if self.use_synthetic:
            return self._generate_synthetic_item(idx)
        else:
            return self._get_dsprites_item(idx)

    def _generate_synthetic_item(self, idx):
        """生成合成数据项"""
        # 创建随机形状
        img = np.zeros((64, 64), dtype=np.float32)

        # 随机选择形状类型
        shape_type = np.random.choice(['square', 'circle', 'triangle'])

        # 随机位置
        center_x = np.random.randint(16, 48)
        center_y = np.random.randint(16, 48)
        size = np.random.randint(8, 16)

        # 绘制形状
        if shape_type == 'square':
            for i in range(max(0, center_y-size), min(64, center_y+size)):
                for j in range(max(0, center_x-size), min(64, center_x+size)):
                    img[i, j] = 1.0
        elif shape_type == 'circle':
            for i in range(64):
                for j in range(64):
                    if (i-center_y)**2 + (j-center_x)**2 <= size**2:
                        img[i, j] = 1.0
        else:  # triangle
            for i in range(max(0, center_y-size), min(64, center_y+size)):
                for j in range(max(0, center_x-int(size*(i-center_y+size)/size), 
                              min(64, center_x+int(size*(i-center_y+size)/size))):
                    img[i, j] = 1.0

        # 随机旋转角度
        angle = np.random.rand() * 2 * math.pi

        # 创建旋转后的图像
        rotated_img = self._rotate_image(img, angle)

        # 转换为torch张量
        img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # [1, 1, 64, 64]
        rotated_img_tensor = torch.from_numpy(rotated_img).unsqueeze(0).unsqueeze(0)  # [1, 1, 64, 64]

        # 动作参数
        action = torch.tensor([angle]).unsqueeze(0)  # [1, 1]

        return img_tensor, action, rotated_img_tensor

    def _rotate_image(self, img, angle):
        """旋转图像"""
        # 创建旋转矩阵
        cos_val = math.cos(angle)
        sin_val = math.sin(angle)
        rotation_matrix = np.array([[cos_val, -sin_val], [sin_val, cos_val]])

        # 创建坐标网格
        x, y = np.meshgrid(np.arange(64), np.arange(64))
        coords = np.stack([x.flatten(), y.flatten()], axis=1)

        # 应用旋转
        center = np.array([31.5, 31.5])  # 图像中心
        centered_coords = coords - center
        rotated_coords = centered_coords @ rotation_matrix.T + center

        # 限制在图像范围内
        valid_mask = (
            (rotated_coords[:, 0] >= 0) & (rotated_coords[:, 0] < 64) &
            (rotated_coords[:, 1] >= 0) & (rotated_coords[:, 1] < 64)
        )

        # 创建旋转后的图像
        rotated_img = np.zeros_like(img)
        rotated_img.flat[valid_mask] = img.flat[
            (rotated_coords[valid_mask, 1].astype(int) * 64 + 
             rotated_coords[valid_mask, 0].astype(int))]

        return rotated_img

    def _get_dsprites_item(self, idx):
        """获取DSprites数据项"""
        # 获取图像
        img = self.imgs[idx].astype(np.float32)
        img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # [1, 1, 64, 64]

        # 获取潜在变量
        latents = self.latents_values[idx]

        # 获取当前方向
        current_orientation = latents[LatentIdx.ORIENT]

        # 随机选择新方向
        new_orientation = np.random.randint(0, self.latents_sizes[LatentIdx.ORIENT])

        # 计算旋转角度（弧度）
        angle = (new_orientation - current_orientation) * (2 * math.pi / self.latents_sizes[LatentIdx.ORIENT])

        # 应用旋转获取新图像
        rotated_img = self._rotate_image(img, angle)
        rotated_img_tensor = torch.from_numpy(rotated_img).unsqueeze(0).unsqueeze(0)  # [1, 1, 64, 64]

        # 动作参数
        action = torch.tensor([angle]).unsqueeze(0)  # [1, 1]

        return img_tensor, action, rotated_img_tensor

    def get_transition_data(self, n_samples=1000):
        """获取转换数据"""
        x1_list = []
        a_list = []
        x2_list = []

        indices = np.random.choice(len(self), min(n_samples, len(self)), replace=False)

        for idx in indices:
            x1, a, x2 = self[idx]
            x1_list.append(x1)
            a_list.append(a)
            x2_list.append(x2)

        x1 = torch.cat(x1_list, dim=0)
        a = torch.cat(a_list, dim=0)
        x2 = torch.cat(x2_list, dim=0)

        return x1, a, x2


# 基于原始项目的群表示类
class DSpritesGroupRepresentation(nn.Module):
    """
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


# 基于原始项目的自编码器类
class DspritesAutoEncoder(nn.Module):
    """
    基于原始项目中的displacementae/networks/autoencoder.py (第30-103行)的AutoEncoder类
    """
    def __init__(self, latent_dim=16):
        super().__init__()
        self.latent_dim = latent_dim

        # 编码器 - 将图像映射到潜在分布的参数
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),  # 64x64 -> 32x32
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 32x32 -> 16x16
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 16x16 -> 8x8
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # 8x8 -> 4x4
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 2 * latent_dim)  # 输出均值和对数方差
        )

        # 解码器 - 将潜在表示映射回图像
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256 * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (256, 4, 4)),  # 4x4
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 4x4 -> 8x8
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 8x8 -> 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 16x16 -> 32x32
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),  # 32x32 -> 64x64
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
