
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence

class Encoder(nn.Module):
    """编码器，将输入数据映射到潜在空间的分布参数"""
    def __init__(self, input_dim, hidden_dims, latent_dim):
        super(Encoder, self).__init__()

        # 构建隐藏层
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        self.hidden_layers = nn.Sequential(*layers)

        # 输出均值和方差
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)

    def forward(self, x):
        h = self.hidden_layers(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

class Decoder(nn.Module):
    """解码器，从潜在表示重建输入"""
    def __init__(self, latent_dim, hidden_dims, output_dim):
        super(Decoder, self).__init__()

        # 构建隐藏层
        layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        self.hidden_layers = nn.Sequential(*layers)

        # 输出层
        self.output_layer = nn.Linear(prev_dim, output_dim)

    def forward(self, z):
        h = self.hidden_layers(z)
        return self.output_layer(h)

class GroupTransform(nn.Module):
    """群变换层，实现群操作在潜在空间中的应用"""
    def __init__(self, latent_dim, group_type='rotation'):
        super(GroupTransform, self).__init__()
        self.latent_dim = latent_dim
        self.group_type = group_type

        if group_type == 'rotation':
            # 对于旋转群，参数化为角度
            self.params = nn.Parameter(torch.zeros(1))
        elif group_type == 'translation':
            # 对于平移群，参数化为平移向量
            self.params = nn.Parameter(torch.zeros(latent_dim))
        else:
            raise ValueError(f"不支持的群类型: {group_type}")

    def forward(self, z):
        if self.group_type == 'rotation':
            # 应用旋转变换
            theta = self.params
            cos_theta = torch.cos(theta)
            sin_theta = torch.sin(theta)

            # 仅对前两维进行旋转
            z_rot = z.clone()
            z_rot[:, 0] = cos_theta * z[:, 0] - sin_theta * z[:, 1]
            z_rot[:, 1] = sin_theta * z[:, 0] + cos_theta * z[:, 1]

            return z_rot
        elif self.group_type == 'translation':
            # 应用平移变换
            return z + self.params
        else:
            return z

class HomomorphismVAE(nn.Module):
    """同态变分自编码器模型"""
    def __init__(self, input_dim, hidden_dims, latent_dim, group_type='rotation'):
        super(HomomorphismVAE, self).__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(input_dim, hidden_dims, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dims, input_dim)
        self.group_transform = GroupTransform(latent_dim, group_type)

    def encode(self, x):
        """编码输入数据"""
        mu, logvar = self.encoder(x)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """重参数化技巧"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """解码潜在表示"""
        return self.decoder(z)

    def transform(self, z):
        """应用群变换"""
        return self.group_transform(z)

    def forward(self, x):
        """前向传播"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        z_transformed = self.transform(z)
        recon_x = self.decode(z_transformed)
        return recon_x, mu, logvar, z, z_transformed

    def loss_function(self, recon_x, x, mu, logvar):
        """计算损失函数"""
        # 重建损失
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')

        # KL散度
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        return recon_loss + kl_loss
