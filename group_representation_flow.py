
#!/usr/bin/env python3
"""
群表示方法的上下文、文件、函数和逻辑流程详解
==========================================

本文档详细列出homomorphismvae中群表示方法所涉及的文件、函数和逻辑流程。
"""

def list_mlp_representation_files_and_functions():
    """
    MLP表示法涉及的文件和函数
    ========================

    核心文件:
    --------
    1. displacementae/grouprepr/mlp_representation.py
       - MLPRepresentation类 (第13-84行)
       - __init__方法 (第24-43行)
       - forward方法 (第68-80行)
       - act方法 (第72-91行)
       - get_example_repr方法 (第93-100行)

    2. displacementae/grouprepr/group_representation.py
       - GroupRepresentation基类 (第33-44行)
       - __init__方法 (第46-60行)
       - act方法 (第72-91行)
       - get_example_repr方法 (第93-100行)

    3. displacementae/grouprepr/varphi.py
       - VarPhi类 (第32-38行)
       - __init__方法 (第40-56行)
       - forward方法 (第58-61行)

    逻辑流程:
    --------
    1. 初始化MLPRepresentation
       - 调用父类GroupRepresentation.__init__ (第24-25行)
       - 创建VarPhi实例 (第29行)
       - 创建MLP网络 (第32-43行)

    2. 前向传播forward
       - 通过VarPhi变换动作向量: a = self.varphi(a) (第76行)
       - 通过MLP网络生成矩阵参数: R = self.net(a) (第77行)
       - 重塑为矩阵形状: R = R.reshape(-1, self.dim_representation, self.dim_representation) (第78行)
       - 可选: 使用指数映射确保可逆性: R = torch.matrix_exp(R) (第79-80行)

    3. 动作应用act
       - 调用forward生成表示矩阵: R = self.forward(a) (第87行)
       - 应用矩阵变换: z_out = torch.einsum("...jk,...k->...j", R, z) (第88行)
       - 可选: 归一化: z_out = self.normalize_vector(z_out) (第90-91行)

    4. 获取示例表示get_example_repr
       - 生成随机动作向量: a = torch.randn(1, self.n_action_units) (第95行)
       - 生成表示矩阵: R = self.forward(a) (第96行)
       - 返回numpy数组: return R[0].detach().cpu().numpy() (第99行)
    """
    print("MLP表示法涉及的文件和函数:")
    print("\n核心文件:")
    print("1. displacementae/grouprepr/mlp_representation.py")
    print("   - MLPRepresentation类 (第13-84行)")
    print("   - __init__方法 (第24-43行)")
    print("   - forward方法 (第68-80行)")
    print("   - act方法 (第72-91行)")
    print("   - get_example_repr方法 (第93-100行)")

    print("\n2. displacementae/grouprepr/group_representation.py")
    print("   - GroupRepresentation基类 (第33-44行)")
    print("   - __init__方法 (第46-60行)")
    print("   - act方法 (第72-91行)")
    print("   - get_example_repr方法 (第93-100行)")

    print("\n3. displacementae/grouprepr/varphi.py")
    print("   - VarPhi类 (第32-38行)")
    print("   - __init__方法 (第40-56行)")
    print("   - forward方法 (第58-61行)")

    print("\n逻辑流程:")
    print("1. 初始化MLPRepresentation")
    print("   - 调用父类GroupRepresentation.__init__ (第24-25行)")
    print("   - 创建VarPhi实例 (第29行)")
    print("   - 创建MLP网络 (第32-43行)")

    print("\n2. 前向传播forward")
    print("   - 通过VarPhi变换动作向量: a = self.varphi(a) (第76行)")
    print("   - 通过MLP网络生成矩阵参数: R = self.net(a) (第77行)")
    print("   - 重塑为矩阵形状: R = R.reshape(-1, self.dim_representation, self.dim_representation) (第78行)")
    print("   - 可选: 使用指数映射确保可逆性: R = torch.matrix_exp(R) (第79-80行)")

    print("\n3. 动作应用act")
    print("   - 调用forward生成表示矩阵: R = self.forward(a) (第87行)")
    print("   - 应用矩阵变换: z_out = torch.einsum("...jk,...k->...j", R, z) (第88行)")
    print("   - 可选: 归一化: z_out = self.normalize_vector(z_out) (第90-91行)")

    print("\n4. 获取示例表示get_example_repr")
    print("   - 生成随机动作向量: a = torch.randn(1, self.n_action_units) (第95行)")
    print("   - 生成表示矩阵: R = self.forward(a) (第96行)")
    print("   - 返回numpy数组: return R[0].detach().cpu().numpy() (第99行)")

def list_block_mlp_representation_files_and_functions():
    """
    块MLP表示法涉及的文件和函数
    ==========================

    核心文件:
    --------
    1. displacementae/grouprepr/block_mlp_representation.py
       - BlockMLPRepresentation类 (第13-82行)
       - __init__方法 (第24-49行)
       - forward方法 (第70-79行)
       - act方法 (继承自GroupRepresentation)

    2. displacementae/grouprepr/group_representation.py
       - GroupRepresentation基类 (第33-44行)
       - __init__方法 (第46-60行)
       - act方法 (第72-91行)
       - get_example_repr方法 (第93-100行)

    3. displacementae/grouprepr/varphi.py
       - VarPhi类 (第32-38行)
       - __init__方法 (第40-56行)
       - forward方法 (第58-61行)

    逻辑流程:
    --------
    1. 初始化BlockMLPRepresentation
       - 调用父类GroupRepresentation.__init__ (第24-25行)
       - 创建VarPhi实例 (第29行)
       - 计算累积维度: self.cumdims = [0] + list(np.cumsum(self.dims)) (第33行)
       - 为每个块创建独立的MLP表示 (第36-47行)
         - subrepr = MLPRepresentation(n_action_units, dim, hidden_units, activation, exponential_map)
         - self.subreps.append(subrepr)

    2. 前向传播forward
       - 通过VarPhi变换动作向量: a = self.varphi(a) (第72行)
       - 初始化全零矩阵: R = torch.zeros(*a.shape[:-1], d, d, device=a.device) (第75-76行)
       - 为每个块生成子表示 (第77-78行)
         - 获取当前块的维度: start, end = self.cumdims[i], self.cumdims[i+1]
         - 生成子块矩阵: block = self.subreps[i](a, use_exponential=use_exponential)
         - 将子块放入对角位置: R[..., start:end, start:end] = block

    3. 动作应用act
       - 继承自GroupRepresentation，与MLP表示法相同

    4. 获取示例表示get_example_repr
       - 继承自GroupRepresentation，与MLP表示法相同
    """
    print("\n\n块MLP表示法涉及的文件和函数:")
    print("\n核心文件:")
    print("1. displacementae/grouprepr/block_mlp_representation.py")
    print("   - BlockMLPRepresentation类 (第13-82行)")
    print("   - __init__方法 (第24-49行)")
    print("   - forward方法 (第70-79行)")
    print("   - act方法 (继承自GroupRepresentation)")

    print("\n2. displacementae/grouprepr/group_representation.py")
    print("   - GroupRepresentation基类 (第33-44行)")
    print("   - __init__方法 (第46-60行)")
    print("   - act方法 (第72-91行)")
    print("   - get_example_repr方法 (第93-100行)")

    print("\n3. displacementae/grouprepr/varphi.py")
    print("   - VarPhi类 (第32-38行)")
    print("   - __init__方法 (第40-56行)")
    print("   - forward方法 (第58-61行)")

    print("\n逻辑流程:")
    print("1. 初始化BlockMLPRepresentation")
    print("   - 调用父类GroupRepresentation.__init__ (第24-25行)")
    print("   - 创建VarPhi实例 (第29行)")
    print("   - 计算累积维度: self.cumdims = [0] + list(np.cumsum(self.dims)) (第33行)")
    print("   - 为每个块创建独立的MLP表示 (第36-47行)")

    print("\n2. 前向传播forward")
    print("   - 通过VarPhi变换动作向量: a = self.varphi(a) (第72行)")
    print("   - 初始化全零矩阵: R = torch.zeros(*a.shape[:-1], d, d, device=a.device) (第75-76行)")
    print("   - 为每个块生成子表示 (第77-78行)")

    print("\n3. 动作应用act")
    print("   - 继承自GroupRepresentation，与MLP表示法相同")

    print("\n4. 获取示例表示get_example_repr")
    print("   - 继承自GroupRepresentation，与MLP表示法相同")

def list_orthogonal_matrix_files_and_functions():
    """
    正交矩阵表示法涉及的文件和函数
    ============================

    核心文件:
    --------
    1. displacementae/grouprepr/blockrots/orthogonal.py
       - OrthogonalMatrix类 (第13-139行)
       - __init__方法 (第15-53行)
       - forward方法 (第97-102行)
       - act方法 (继承自GroupRepresentation)
       - rotation_matrices方法 (第104-106行)
       - get_example_repr方法 (第124-133行)

    2. displacementae/grouprepr/group_representation.py
       - GroupRepresentation基类 (第33-44行)
       - __init__方法 (第46-60行)
       - act方法 (第72-91行)

    3. displacementae/grouprepr/blockrots/_block_diag.py
       - _block_diag函数 (用于组装块对角矩阵)

    逻辑流程:
    --------
    1. 初始化OrthogonalMatrix
       - 调用父类GroupRepresentation.__init__ (第18行)
       - 检查维度是否为偶数: assert dim_representation % 2 == 0 (第20-21行)
       - 设置动作单元数: self.n_action_units = dim_representation // 2 (第23行)
       - 初始化旋转基矩阵: self.rot_basis = torch.tensor([[1., 0.], [0., 1.]], device=device) (第26-27行)
       - 可选: 学习旋转基矩阵 (第29-42行)

    2. 前向传播forward
       - 检查输入维度: if a.shape[-1] != self.n_action_units (第99-100行)
       - 生成旋转矩阵: rot_mats = self.rotation_matrices(a) (第101行)
       - 组装成块对角矩阵: return _block_diag(rot_mats) (第102行)

    3. 生成旋转矩阵rotation_matrices
       - 计算cos和sin: u = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1) (第105行)
       - 与旋转基矩阵相乘生成2x2旋转矩阵: return torch.tensordot(u, self.rot_basis, dims=[[-1], [0]]) (第106行)

    4. 动作应用act
       - 继承自GroupRepresentation，与MLP表示法相同

    5. 获取示例表示get_example_repr
       - 如果提供了动作向量a，直接使用: if a is not None (第126-127行)
       - 否则生成随机动作向量: a = torch.randn(1, self.n_action_units) (第129行)
       - 生成表示矩阵: R = self.forward(a) (第131行)
       - 返回numpy数组: return R[0].detach().cpu().numpy() (第132行)
    """
    print("\n\n正交矩阵表示法涉及的文件和函数:")
    print("\n核心文件:")
    print("1. displacementae/grouprepr/blockrots/orthogonal.py")
    print("   - OrthogonalMatrix类 (第13-139行)")
    print("   - __init__方法 (第15-53行)")
    print("   - forward方法 (第97-102行)")
    print("   - act方法 (继承自GroupRepresentation)")
    print("   - rotation_matrices方法 (第104-106行)")
    print("   - get_example_repr方法 (第124-133行)")

    print("\n2. displacementae/grouprepr/group_representation.py")
    print("   - GroupRepresentation基类 (第33-44行)")
    print("   - __init__方法 (第46-60行)")
    print("   - act方法 (第72-91行)")

    print("\n3. displacementae/grouprepr/blockrots/_block_diag.py")
    print("   - _block_diag函数 (用于组装块对角矩阵)")

    print("\n逻辑流程:")
    print("1. 初始化OrthogonalMatrix")
    print("   - 调用父类GroupRepresentation.__init__ (第18行)")
    print("   - 检查维度是否为偶数: assert dim_representation % 2 == 0 (第20-21行)")
    print("   - 设置动作单元数: self.n_action_units = dim_representation // 2 (第23行)")
    print("   - 初始化旋转基矩阵: self.rot_basis = torch.tensor([[1., 0.], [0., 1.]], device=device) (第26-27行)")
    print("   - 可选: 学习旋转基矩阵 (第29-42行)")

    print("\n2. 前向传播forward")
    print("   - 检查输入维度: if a.shape[-1] != self.n_action_units (第99-100行)")
    print("   - 生成旋转矩阵: rot_mats = self.rotation_matrices(a) (第101行)")
    print("   - 组装成块对角矩阵: return _block_diag(rot_mats) (第102行)")

    print("\n3. 生成旋转矩阵rotation_matrices")
    print("   - 计算cos和sin: u = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1) (第105行)")
    print("   - 与旋转基矩阵相乘生成2x2旋转矩阵: return torch.tensordot(u, self.rot_basis, dims=[[-1], [0]]) (第106行)")

    print("\n4. 动作应用act")
    print("   - 继承自GroupRepresentation，与MLP表示法相同")

    print("\n5. 获取示例表示get_example_repr")
    print("   - 如果提供了动作向量a，直接使用: if a is not None (第126-127行)")
    print("   - 否则生成随机动作向量: a = torch.randn(1, self.n_action_units) (第129行)")
    print("   - 生成表示矩阵: R = self.forward(a) (第131行)")
    print("   - 返回numpy数组: return R[0].detach().cpu().numpy() (第132行)")

def list_common_files_and_functions():
    """
    三种表示方法共用的文件和函数
    ==========================

    核心文件:
    --------
    1. displacementae/grouprepr/group_representation.py
       - GroupRepresentation基类 (第33-44行)
       - __init__方法 (第46-60行)
       - act方法 (第72-91行)
       - get_example_repr方法 (第93-100行)
       - normalize_vector方法 (第102-106行)

    2. displacementae/grouprepr/varphi.py
       - VarPhi类 (第32-38行)
       - __init__方法 (第40-56行)
       - forward方法 (第58-61行)

    逻辑流程:
    --------
    1. 初始化GroupRepresentation
       - 设置基本参数: n_action_units, dim_representation (第47-48行)
       - 设置归一化选项: normalize_post_action (第50行)
       - 设置指数映射选项: exponential_map (第52行)

    2. 动作应用act
       - 生成表示矩阵: R = self.forward(a) (第87行)
       - 应用矩阵变换: z_out = torch.einsum("...jk,...k->...j", R, z) (第88行)
       - 可选: 归一化: z_out = self.normalize_vector(z_out) (第90-91行)

    3. 向量归一化normalize_vector
       - 计算向量范数: norm = torch.norm(z, dim=-1, keepdim=True) (第104行)
       - 避免除零: norm = torch.where(norm == 0, torch.ones_like(norm), norm) (第105行)
       - 归一化: return z / norm (第106行)

    4. 获取示例表示get_example_repr
       - 生成随机动作向量: a = torch.randn(1, self.n_action_units) (第95行)
       - 生成表示矩阵: R = self.forward(a) (第96行)
       - 返回numpy数组: return R[0].detach().cpu().numpy() (第99行)

    5. VarPhi变换
       - 初始化: 创建线性层和激活函数 (第40-56行)
       - 前向传播: 应用线性层和激活函数 (第58-61行)
    """
    print("\n\n三种表示方法共用的文件和函数:")
    print("\n核心文件:")
    print("1. displacementae/grouprepr/group_representation.py")
    print("   - GroupRepresentation基类 (第33-44行)")
    print("   - __init__方法 (第46-60行)")
    print("   - act方法 (第72-91行)")
    print("   - get_example_repr方法 (第93-100行)")
    print("   - normalize_vector方法 (第102-106行)")

    print("\n2. displacementae/grouprepr/varphi.py")
    print("   - VarPhi类 (第32-38行)")
    print("   - __init__方法 (第40-56行)")
    print("   - forward方法 (第58-61行)")

    print("\n逻辑流程:")
    print("1. 初始化GroupRepresentation")
    print("   - 设置基本参数: n_action_units, dim_representation (第47-48行)")
    print("   - 设置归一化选项: normalize_post_action (第50行)")
    print("   - 设置指数映射选项: exponential_map (第52行)")

    print("\n2. 动作应用act")
    print("   - 生成表示矩阵: R = self.forward(a) (第87行)")
    print("   - 应用矩阵变换: z_out = torch.einsum("...jk,...k->...j", R, z) (第88行)")
    print("   - 可选: 归一化: z_out = self.normalize_vector(z_out) (第90-91行)")

    print("\n3. 向量归一化normalize_vector")
    print("   - 计算向量范数: norm = torch.norm(z, dim=-1, keepdim=True) (第104行)")
    print("   - 避免除零: norm = torch.where(norm == 0, torch.ones_like(norm), norm) (第105行)")
    print("   - 归一化: return z / norm (第106行)")

    print("\n4. 获取示例表示get_example_repr")
    print("   - 生成随机动作向量: a = torch.randn(1, self.n_action_units) (第95行)")
    print("   - 生成表示矩阵: R = self.forward(a) (第96行)")
    print("   - 返回numpy数组: return R[0].detach().cpu().numpy() (第99行)")

    print("\n5. VarPhi变换")
    print("   - 初始化: 创建线性层和激活函数 (第40-56行)")
    print("   - 前向传播: 应用线性层和激活函数 (第58-61行)")

def visualize_logic_flow():
    """
    可视化三种表示方法的逻辑流程
    ==========================

    MLP表示法逻辑流程:
    -----------------
    1. 初始化
       └── GroupRepresentation.__init__
           ├── 设置基本参数
           ├── 设置归一化选项
           └── 设置指数映射选项
       └── MLPRepresentation.__init__
           ├── 创建VarPhi实例
           └── 创建MLP网络

    2. 前向传播forward
       └── 通过VarPhi变换动作向量
       └── 通过MLP网络生成矩阵参数
       └── 重塑为矩阵形状
       └── 可选: 使用指数映射确保可逆性

    3. 动作应用act
       └── 生成表示矩阵
       └── 应用矩阵变换
       └── 可选: 归一化

    块MLP表示法逻辑流程:
    -------------------
    1. 初始化
       └── GroupRepresentation.__init__
           ├── 设置基本参数
           ├── 设置归一化选项
           └── 设置指数映射选项
       └── BlockMLPRepresentation.__init__
           ├── 创建VarPhi实例
           ├── 计算累积维度
           └── 为每个块创建独立的MLP表示

    2. 前向传播forward
       └── 通过VarPhi变换动作向量
       └── 初始化全零矩阵
       └── 为每个块生成子表示
           ├── 获取当前块的维度
           ├── 生成子块矩阵
           └── 将子块放入对角位置

    3. 动作应用act
       └── 继承自GroupRepresentation

    正交矩阵表示法逻辑流程:
    ---------------------
    1. 初始化
       └── GroupRepresentation.__init__
           ├── 设置基本参数
           ├── 设置归一化选项
           └── 设置指数映射选项
       └── OrthogonalMatrix.__init__
           ├── 检查维度是否为偶数
           ├── 设置动作单元数
           ├── 初始化旋转基矩阵
           └── 可选: 学习旋转基矩阵

    2. 前向传播forward
       └── 检查输入维度
       └── 生成旋转矩阵
           ├── 计算cos和sin
           └── 与旋转基矩阵相乘生成2x2旋转矩阵
       └── 组装成块对角矩阵

    3. 动作应用act
       └── 继承自GroupRepresentation
    """
    print("\n\n可视化三种表示方法的逻辑流程:")
    print("\nMLP表示法逻辑流程:")
    print("-----------------")
    print("1. 初始化")
    print("   └── GroupRepresentation.__init__")
    print("       ├── 设置基本参数")
    print("       ├── 设置归一化选项")
    print("       └── 设置指数映射选项")
    print("   └── MLPRepresentation.__init__")
    print("       ├── 创建VarPhi实例")
    print("       └── 创建MLP网络")

    print("\n2. 前向传播forward")
    print("   └── 通过VarPhi变换动作向量")
    print("   └── 通过MLP网络生成矩阵参数")
    print("   └── 重塑为矩阵形状")
    print("   └── 可选: 使用指数映射确保可逆性")

    print("\n3. 动作应用act")
    print("   └── 生成表示矩阵")
    print("   └── 应用矩阵变换")
    print("   └── 可选: 归一化")

    print("\n块MLP表示法逻辑流程:")
    print("-------------------")
    print("1. 初始化")
    print("   └── GroupRepresentation.__init__")
    print("       ├── 设置基本参数")
    print("       ├── 设置归一化选项")
    print("       └── 设置指数映射选项")
    print("   └── BlockMLPRepresentation.__init__")
    print("       ├── 创建VarPhi实例")
    print("       ├── 计算累积维度")
    print("       └── 为每个块创建独立的MLP表示")

    print("\n2. 前向传播forward")
    print("   └── 通过VarPhi变换动作向量")
    print("   └── 初始化全零矩阵")
    print("   └── 为每个块生成子表示")
    print("       ├── 获取当前块的维度")
    print("       ├── 生成子块矩阵")
    print("       └── 将子块放入对角位置")

    print("\n3. 动作应用act")
    print("   └── 继承自GroupRepresentation")

    print("\n正交矩阵表示法逻辑流程:")
    print("---------------------")
    print("1. 初始化")
    print("   └── GroupRepresentation.__init__")
    print("       ├── 设置基本参数")
    print("       ├── 设置归一化选项")
    print("       └── 设置指数映射选项")
    print("   └── OrthogonalMatrix.__init__")
    print("       ├── 检查维度是否为偶数")
    print("       ├── 设置动作单元数")
    print("       ├── 初始化旋转基矩阵")
    print("       └── 可选: 学习旋转基矩阵")

    print("\n2. 前向传播forward")
    print("   └── 检查输入维度")
    print("   └── 生成旋转矩阵")
    print("       ├── 计算cos和sin")
    print("       └── 与旋转基矩阵相乘生成2x2旋转矩阵")
    print("   └── 组装成块对角矩阵")

    print("\n3. 动作应用act")
    print("   └── 继承自GroupRepresentation")

def main():
    """主函数，列出所有文件、函数和逻辑流程"""
    print("群表示方法的上下文、文件、函数和逻辑流程详解")
    print("=" * 60)

    # 列出三种表示方法的文件和函数
    list_mlp_representation_files_and_functions()
    list_block_mlp_representation_files_and_functions()
    list_orthogonal_matrix_files_and_functions()

    # 列出共用的文件和函数
    list_common_files_and_functions()

    # 可视化逻辑流程
    visualize_logic_flow()

    print("\n\n===== 总结 =====")
    print("三种群表示方法共享GroupRepresentation基类和VarPhi变换，")
    print("但各自有不同的实现细节和逻辑流程。")
    print("\nMLP表示法通过完整的MLP网络生成矩阵，")
    print("块MLP表示法生成块对角矩阵，")
    print("正交矩阵表示法专门生成正交矩阵。")
    print("\n选择哪种方法取决于具体的应用场景和群结构。")

if __name__ == "__main__":
    main()
