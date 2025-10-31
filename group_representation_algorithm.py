
#!/usr/bin/env python3
"""
群作用生成矩阵的核心算法
=====================

本文档总结了homomorphismvae项目中群作用如何生成矩阵的核心算法，所有内容均来源于项目中的实际代码。

1. 核心概念
----------
群表示是一个从抽象群作用空间到可逆矩阵空间的映射。在homomorphismvae中，这种映射通过以下组件实现：

- GroupRepresentation: 群表示的抽象基类
  来源: displacementae/grouprepr/group_representation.py (第33-44行)

- VarPhi: 动作单元的混合函数
  来源: displacementae/grouprepr/varphi.py (第32-38行)

- 具体实现类: 如MLPRepresentation, OrthogonalMatrix等
  来源: displacementae/grouprepr/目录下的各种实现文件

2. 核心算法流程
--------------
群作用生成矩阵的核心流程如下：

a) 输入动作向量 a ∈ R^n_action_units
b) 通过VarPhi函数进行变换: a' = φ(a)
   来源: displacementae/grouprepr/group_representation.py (第62-64行)
c) 将a'输入到具体表示网络中生成矩阵参数
d) 根据不同的表示方法构造最终的表示矩阵

3. 具体实现方法
--------------

3.1 MLP表示法 (MLPRepresentation)
--------------------------------
这是最通用的方法，通过多层感知机将动作向量映射到矩阵空间:
来源: displacementae/grouprepr/mlp_representation.py

```python
def forward(self, a: torch.Tensor, use_exponential:bool=None) -> torch.Tensor:
    """
    来源: displacementae/grouprepr/mlp_representation.py (第68-80行)
    """
    if use_exponential is None:
        use_exponential = self.exponential_map
    # 1. 通过VarPhi变换动作向量
    a = self.varphi(a)
    # 2. 通过MLP网络生成矩阵参数
    R = self.net(a)  # 输出形状: [batch_size, dim_representation^2]
    # 3. 重塑为矩阵形状
    R = R.reshape(-1, self.dim_representation, self.dim_representation)
    # 4. 可选: 使用指数映射确保可逆性
    if use_exponential:
        R = torch.matrix_exp(R)
    return R
```

3.2 块MLP表示法 (BlockMLPRepresentation)
------------------------------------
这种方法生成块对角矩阵，每个块由独立的MLP生成:
来源: displacementae/grouprepr/block_mlp_representation.py

```python
def forward(self, a: torch.Tensor, use_exponential:bool=None) -> torch.Tensor:
    """
    来源: displacementae/grouprepr/block_mlp_representation.py (第70-79行)
    """
    if use_exponential is None:
        use_exponential = self.exponential_map
    # 1. 通过VarPhi变换动作向量
    a = self.varphi(a)
    # 2. 初始化全零矩阵
    d = self.dim_representation
    R = torch.zeros(*a.shape[:-1],d,d,device=a.device)
    # 3. 为每个块生成子表示
    for i in range(self.n_subreps):
        # 获取当前块的维度
        start, end = self.cumdims[i], self.cumdims[i+1]
        # 生成子块矩阵
        block = self.subreps[i](a,use_exponential=use_exponential)
        # 将子块放入对角位置
        R[..., start:end, start:end] = block
    return R
```

3.3 正交矩阵表示法 (OrthogonalMatrix)
--------------------------------
这种方法专门用于生成正交矩阵，特别适用于旋转群:
来源: displacementae/grouprepr/blockrots/orthogonal.py

```python
def forward(self, a):
    """
    来源: displacementae/grouprepr/blockrots/orthogonal.py (第97-102行)
    """
    # 1. 检查输入维度
    if a.shape[-1] != self.n_action_units:
        raise ValueError(
            f'Expected input last dimension to be {self.n_action_units}, received {a.shape[-1]}')
    # 2. 生成旋转矩阵
    rot_mats = self.rotation_matrices(a)  # 生成2x2旋转块
    # 3. 组装成块对角矩阵
    return _block_diag(rot_mats)

def rotation_matrices(self, angle):
    """
    来源: displacementae/grouprepr/blockrots/orthogonal.py (第104-106行)
    """
    # 1. 计算cos和sin
    u = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
    # 2. 与旋转基矩阵相乘生成2x2旋转矩阵
    return torch.tensordot(u, self.rot_basis, dims=[[-1], [0]])
```

4. 群作用在表示空间上的应用
------------------------
一旦生成表示矩阵，就可以通过矩阵乘法将其应用于表示空间中的向量:
来源: displacementae/grouprepr/group_representation.py

```python
def act(self, a: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """
    来源: displacementae/grouprepr/group_representation.py (第72-91行)

    对输入表示向量z应用动作a的表示矩阵

    Args:
        a: 动作向量，形状: [batch_size, n_action]
        z: 表示向量，形状: [batch_size, dim_representation]

    Returns:
        变换后的表示向量，形状: [batch_size, dim_representation]
    """
    # 1. 生成表示矩阵
    R = self.forward(a)  # 形状: [batch_size, dim_representation, dim_representation]

    # 2. 应用矩阵变换
    z_out = torch.einsum("...jk,...k->...j",R,z)

    # 3. 可选: 归一化
    if self.normalize_post_action:
        z_out = self.normalize_vector(z_out)

    return z_out
```

5. 群同态约束
-----------
为了确保群表示保持群结构，需要满足同态约束:
ρ(a₁ ⊕ a₂) = ρ(a₁) · ρ(a₂)

在训练过程中，可以通过添加损失项来强制这一约束:
(此部分为概念说明，非直接来源于代码)

```python
def homomorphism_loss(self, a1, a2):
    # 计算两个动作的表示矩阵
    R1 = self.forward(a1)
    R2 = self.forward(a2)

    # 计算组合动作的表示矩阵
    a_combined = self.combine_actions(a1, a2)
    R_combined = self.forward(a_combined)

    # 计算同态约束损失
    return F.mse_loss(R_combined, torch.matmul(R1, R2))
```

6. 总结
------
homomorphismvae中的群表示核心算法是将抽象群动作转换为可逆矩阵的过程。
不同的实现方法适用于不同类型的群结构，但都遵循相同的基本流程:
1. 变换动作向量 (来源: displacementae/grouprepr/group_representation.py 第62-64行)
2. 生成矩阵参数 (来源: displacementae/grouprepr/mlp_representation.py 第76-77行)
3. 构造表示矩阵 (来源: displacementae/grouprepr/mlp_representation.py 第78行)
4. 应用于表示空间 (来源: displacementae/grouprepr/group_representation.py 第87行)

这些表示确保了群结构在表示空间中的保持，为变分自编码器提供了强大的几何约束。
