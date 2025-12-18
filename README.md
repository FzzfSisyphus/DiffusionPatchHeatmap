# DiffusionPatchHeatmap ## change replaybuffer to realdata

把`replaybuffer`直接复制粘贴到当前文件夹下即可

使用`uv sync` 一键安装依赖

核心思路：

### 1. 概述 (Overview)
本项目旨在构建一个基于生成式模型（Generative Model）的视觉抓取策略，专门用于解决柔性物体（如衣物）在 Bin Picking 场景下的抓取点检测问题。

核心变更： 摒弃传统的坐标回归（Coordinate Regression）方案，采用 Pixel-wise Diffusion Policy。
设计目标： 解决柔性物体抓取点分布的“多模态（Multimodality）”问题，即对于同一输入图像，存在多个合法的抓取点。模型应输出抓取意图的概率分布（Heatmap），而非单一的坐标均值。

### 2. 系统架构 (System Architecture)
#### 2.1 数据流 (Data Flow)
Input: RGB 图像 (来自手眼相机或固定相机)。
Perception: DINOv2 提取高维空间特征。
Generation: Diffusion U-Net 根据特征逐步去噪，生成 Action Heatmap。
Post-Process: 寻找 Heatmap 峰值 -> 结合深度图 (Depth) -> 映射为世界坐标 $(x, y, z)$。
Execution: 机械臂执行抓取。
#### 2.2 关键组件
Backbone: DINOv2 (ViT-B/14) - Frozen.
Policy Model: Conditional U-Net (Noise Prediction Network).
Scheduler: DDIM (Denoising Diffusion Implicit Models) for fast inference.
### 3. 模型详细设计 (Model Specification)
#### 3.1 输入与输出定义
输入图像 ($I$): $224 \times 224 \times 3$ (RGB).
动作空间 (Action Space / $x_0$): $H \times W \times K$ 的张量。
$H, W$: 特征图分辨率 (e.g., $16 \times 16$ 或上采样回 $224 \times 224$)。
$K$: 动作通道数。
Option A (吸盘): $K=1$ (Affordance Score / Probability).
Option B (二指夹爪): $K=3$ (Score, $\cos 2\theta$, $\sin 2\theta$) 用于表示抓取置信度及旋转角度。
3.2 网络架构 (Network Architecture)
模型采用 Conditional U-Net 架构，这是一种全卷积网络，保留了严格的空间对应关系（Spatial Correspondence）。

##### A. Condition Encoder (特征提取器)
Model: dinov2_vitb14 (Facebook Research).
Operation: Forward pass 提取 Patch Tokens。
Output Shape: $B \times 768 \times 16 \times 16$ (假设输入为 224x224，Patch Size=14)。
Note: 冻结参数 (Frozen)，不参与梯度更新。
##### B. Feature Adapter (适配层)
Layer: Conv2d(in=768, out=128, kernel=1) + GroupNorm + SiLU.
Purpose: 将 DINOv2 的高维特征降维，以便与 U-Net 的计算量匹配。
C. Diffusion U-Net (噪声预测网络)
这是一个标准的 U-Net，但在输入端和中间层进行了修改以支持条件注入。

##### 输入 (Input):

Noisy Action ($x_t$): Shape $[B, K, 16, 16]$
Condition ($C$): Shape $[B, 128, 16, 16]$ (来自 Adapter)
Timestep ($t$): 标量，通过 Sinusoidal Embedding 映射为向量。
融合策略 (Fusion Strategy): Early Fusion (Concatenation)

将 Noisy Action 和 Condition 在 Channel 维度拼接。
U-Net 输入通道数 = $K + 128$。
结构细节:

Downsample Blocks: ResNet Block -> Downsample (Conv stride 2).
Upsample Blocks: ResNet Block -> Upsample (ConvTranspose or Interpolate).
Time Injection: 时间嵌入向量 ($t_{emb}$) 添加到每个 ResNet Block 的中间特征上 (Scale & Shift 或简单的 Addition)。
Output Layer: Conv2d(out=K, kernel=1)。输出预测的噪声 $\epsilon$ (或直接预测 $x_0$，视 Scheduler 配置而定)。
#### 3.3 伪代码描述 (PyTorch Style)
        
    # 3. U-Net (Simplified representation)
    # Input channels: K (noisy action) + 128 (condition)
    self.unet = ConditionalUNet(in_channels=128+1, out_channels=1)

    def forward(self, rgb_image, noisy_action, t):
        # Feature Extraction
        with torch.no_grad():
            # Extract patch tokens, reshape to [B, 768, H, W]
            features = self.backbone.forward_features(rgb_image)["x_norm_patchtokens"]
            B, N, C = features.shape
            H = W = int(N**0.5)
            features = features.permute(0, 2, 1).reshape(B, C, H, W)
            
        # Conditioning
        cond = self.adapter(features)
        
        # Concatenate (Early Fusion)
        unet_input = torch.cat([noisy_action, cond], dim=1)
        
        # Predict Noise
        noise_pred = self.unet(unet_input, t)
        return noise_pred



### 4. 训练与推理 (Training & Inference)
#### 4.1 训练策略 (Training)
Loss Function: MSE Loss $||\epsilon - \epsilon_\theta(x_t, t, C)||^2$。
Ground Truth Generation:
将 Rule-based 脚本生成的成功抓取点 $(u, v)$ 转换为高斯热力图 (Gaussian Heatmap)。
对于失败的样本，直接丢弃或作为 Negative Sample（高级用法，暂不建议初期使用）。
Data Augmentation:
必须: 随机旋转 (Random Rotation 0-360°)，并同步旋转 Ground Truth 坐标/角度。
必须: 随机裁剪 (Random Crop) 和 颜色抖动 (Color Jitter)。
#### 4.2 推理策略 (Inference)
Scheduler: DDIM (Denoising Diffusion Implicit Models)。
Steps: 建议 8-16 步 (Trade-off between speed and quality)。
Process:
采样纯高斯噪声 $x_T \sim \mathcal{N}(0, I)$。
输入 RGB 图像提取特征 $C$。
迭代去噪 $T \rightarrow 0$。
得到最终 Heatmap $x_0$。
Post-Processing:
对 Heatmap 应用高斯平滑。
寻找 argmax 得到像素坐标 $(u, v)$。
查询深度图 $D(u, v)$，反投影得到相机坐标系下的 $(x, y, z)$。
### 5. 设计原理与评估 (Rationale & Evaluation)
#### 5.1 为什么不直接回归坐标 (x, y, z)?
多模态灾难: 衣服上有无数个可抓点。MSE Loss 会强迫模型学习所有点的“平均值”，导致预测点落在两个褶皱之间的平滑区域（不可抓取）。
Diffusion 的优势: 学习的是分布 $p(Action|Image)$。在推理时，它会收敛到分布中的某一个 Mode（峰值），保证生成的点是真实可行的抓取点，而非平均值。
#### 5.2 为什么使用 Pixel-wise (Fully Convolutional)?
平移等变性 (Translation Equivariance): 物体在图中移动，输出的热力图应随之移动。全卷积结构天然具备此特性。
分辨率无关: 理论上可以接受任意尺寸的输入（受限于 DINO Patch Size 的倍数）。
#### 5.3 评估指标
离线指标:
Peak Distance: 预测 Heatmap 的峰值与最近 Ground Truth 点的欧氏距离。
Success Rate (Simulated): 在验证集上生成的点是否落在标注的 Mask 内。
在线指标 (实机):
Grasp Success Rate (GSR): 成功抓起/尝试次数。
Clearing Rate: 清空料箱所需的平均尝试次数。