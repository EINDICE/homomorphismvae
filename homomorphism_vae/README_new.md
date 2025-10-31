# 同态变分自编码器 (Homomorphism VAE)

这是一个模块化的同态变分自编码器实现，用于学习数据中的群不变表示。

## 项目结构

```
homomorphismvae/
├── homomorphism_vae/
│   ├── __init__.py         # 包初始化文件
│   ├── models.py           # 模型定义
│   ├── data.py             # 数据处理
│   ├── training.py         # 训练和评估
│   ├── visualization.py    # 可视化工具
│   └── main.py             # 主接口文件
├── demo.py                 # 简单演示脚本
└── README.md               # 项目说明
```

## 模块说明

### models.py
包含同态变分自编码器的核心模型定义：
- `Encoder`: 编码器，将输入数据映射到潜在空间的分布参数
- `Decoder`: 解码器，从潜在表示重建输入
- `GroupTransform`: 群变换层，实现群操作在潜在空间中的应用
- `HomomorphismVAE`: 同态变分自编码器主模型

### data.py
数据处理模块：
- `SyntheticDataset`: 合成数据集类，支持多种数据类型
- `get_dataloader`: 创建数据加载器
- `visualize_data`: 可视化数据分布

### training.py
训练和评估模块：
- `train`: 训练模型
- `evaluate`: 评估模型
- `visualize_latent_space`: 可视化潜在空间
- `visualize_reconstruction`: 可视化重建效果

### visualization.py
可视化工具模块：
- `visualize_swiss_roll`: 可视化瑞士卷数据集
- `visualize_2d_data`: 可视化二维数据
- `visualize_latent_transformation`: 可视化潜在空间中的群变换
- `plot_training_curves`: 绘制训练曲线
- `visualize_reconstruction_comparison`: 可视化原始数据与重建数据的对比

### main.py
主接口文件，提供命令行接口，支持各种参数配置。

## 安装依赖

```bash
pip install torch numpy matplotlib scikit-learn
```

## 使用方法

### 1. 使用演示脚本

最简单的方式是运行演示脚本：

```bash
python level3_demo.py
```

这将使用默认参数（瑞士卷数据集、旋转群变换）运行同态变分自编码器，并显示可视化结果。

### 2. 使用命令行接口

更灵活的方式是使用命令行接口：

```bash
python -m homomorphism_vae.main --data_type swiss_roll --group_type rotation --epochs 100 --visualize --save_model
```

支持的参数：
- `--data_type`: 数据集类型 (swiss_roll, moons, circles, gaussian_mixture)
- `--group_type`: 群变换类型 (rotation, translation)
- `--epochs`: 训练轮次
- `--batch_size`: 批次大小
- `--learning_rate`: 学习率
- `--n_samples`: 数据样本数量
- `--noise`: 数据噪声水平
- `--random_state`: 随机种子
- `--output_dir`: 输出目录
- `--save_model`: 是否保存模型
- `--visualize`: 是否生成可视化结果
- `--use_cuda`: 是否使用CUDA

### 3. 在Python代码中使用

也可以在Python代码中直接使用各个模块：

```python
import torch
from homomorphism_vae.data import get_dataloader
from homomorphism_vae.models import HomomorphismVAE
from homomorphism_vae.training import train
from homomorphism_vae.visualization import visualize_latent_transformation

# 创建数据加载器
dataloader, dataset = get_dataloader(data_type='swiss_roll', n_samples=1000)

# 创建模型
model = HomomorphismVAE(input_dim=2, hidden_dims=[64, 32], latent_dim=2, group_type='rotation')

# 训练模型
train_losses = train(model, dataloader, epochs=100)

# 可视化潜在空间变换
visualize_latent_transformation(model, dataloader)
```

## 模型特点

1. **群不变表示学习**: 模型学习对特定群变换（如旋转、平移）不变的表示。
2. **模块化设计**: 各组件分离，易于扩展和修改。
3. **可视化支持**: 提供丰富的可视化工具，帮助理解模型学习过程。
4. **多种数据集支持**: 支持多种合成数据集，便于实验。

## 示例结果

运行模型后，您将看到以下可视化结果：
1. 原始数据分布
2. 训练损失曲线
3. 潜在空间中的群变换效果
4. 原始数据与重建数据的对比

## 贡献

欢迎提交问题报告和改进建议！
