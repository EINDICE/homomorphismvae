
import torch
import argparse
import os
from homomorphism_vae.data import get_dataloader
from homomorphism_vae.models import HomomorphismVAE
from homomorphism_vae.training import train, evaluate
from homomorphism_vae.visualization import (
    visualize_2d_data, 
    visualize_latent_transformation,
    plot_training_curves,
    visualize_reconstruction_comparison
)

def main(args):
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")
    print(f"使用设备: {device}")

    # 创建数据加载器
    dataloader, dataset = get_dataloader(
        data_type=args.data_type,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
        noise=args.noise,
        random_state=args.random_state
    )

    # 创建模型
    model = HomomorphismVAE(
        input_dim=2,  # 二维输入
        hidden_dims=[64, 32],  # 隐藏层维度
        latent_dim=2,  # 潜在空间维度
        group_type=args.group_type
    )

    # 可视化原始数据
    if args.visualize:
        X = dataset.get_data()
        fig = visualize_2d_data(X, title=f'{args.data_type} 数据集')
        os.makedirs(args.output_dir, exist_ok=True)
        fig.savefig(f'{args.output_dir}/{args.data_type}_data.png')

    # 训练模型
    print("开始训练模型...")
    train_losses = train(
        model, 
        dataloader, 
        epochs=args.epochs,
        lr=args.learning_rate,
        device=device
    )

    # 评估模型
    print("评估模型...")
    evaluate(model, dataloader, device=device)

    # 保存模型
    if args.save_model:
        os.makedirs(args.output_dir, exist_ok=True)
        torch.save(model.state_dict(), f'{args.output_dir}/homomorphism_vae_{args.group_type}.pth')
        print(f"模型已保存至 {args.output_dir}/homomorphism_vae_{args.group_type}.pth")

    # 可视化训练曲线
    if args.visualize:
        fig = plot_training_curves(train_losses)
        fig.savefig(f'{args.output_dir}/training_curves.png')

        # 可视化潜在空间变换
        fig = visualize_latent_transformation(model, dataloader, device=device)
        fig.savefig(f'{args.output_dir}/latent_transformation.png')

        # 可视化重建效果
        fig = visualize_reconstruction_comparison(model, dataloader, dataset, device=device)
        fig.savefig(f'{args.output_dir}/reconstruction_comparison.png')

        print(f"可视化结果已保存至 {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='同态变分自编码器演示')

    # 数据参数
    parser.add_argument('--data_type', type=str, default='swiss_roll',
                        choices=['swiss_roll', 'moons', 'circles', 'gaussian_mixture'],
                        help='数据集类型')
    parser.add_argument('--n_samples', type=int, default=1000, help='数据样本数量')
    parser.add_argument('--noise', type=float, default=0.1, help='数据噪声水平')
    parser.add_argument('--random_state', type=int, default=42, help='随机种子')

    # 模型参数
    parser.add_argument('--group_type', type=str, default='rotation',
                        choices=['rotation', 'translation'],
                        help='群变换类型')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=100, help='训练轮次')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='学习率')
    parser.add_argument('--use_cuda', action='store_true', help='是否使用CUDA')

    # 输出参数
    parser.add_argument('--output_dir', type=str, default='output', help='输出目录')
    parser.add_argument('--save_model', action='store_true', help='是否保存模型')
    parser.add_argument('--visualize', action='store_true', help='是否生成可视化结果')

    args = parser.parse_args()
    main(args)
