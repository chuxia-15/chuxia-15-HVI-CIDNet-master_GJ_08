import torch
import torch.nn as nn
import torch.fft

class FrequencySelectionBlock(nn.Module):
    """
    [核心创新 - 升级版] 幅度-相位解耦频域模块
    (Amplitude-Phase Decoupled Frequency Block)
    
    Paper Method Description:
    Unlike traditional frequency learning that treats real and imaginary parts as coupled channels,
    we decouple the frequency domain into Amplitude (Magnitude) and Phase components.
    - Amplitude Branch: Learns global illumination and contrast adjustment (Crucial for Low-light).
    - Phase Branch: Preserves structural details and removes high-frequency noise artifacts.
    """
    def __init__(self, channels):
        super(FrequencySelectionBlock, self).__init__()
        
        # 1. 幅度分支 (Amplitude Branch)
        # 物理意义：控制全局光照强度和对比度。低光照增强主要依赖此分支恢复亮度。
        self.amp_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1)
        )
        
        # 2. 相位分支 (Phase Branch)
        # 物理意义：控制图像的纹理结构和边缘。
        # 注意：相位对图像结构非常敏感，使用残差学习来微调，避免破坏物体边缘。
        self.phase_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1)
        )
        
    def forward(self, x):
        # 1. FFT 变换 (RFFT2 for efficiency with real inputs)
        # x shape: [B, C, H, W]
        # x_fft shape: [B, C, H, W/2 + 1] (Complex)
        x_fft = torch.fft.rfft2(x, norm='backward')
        
        # 2. 解耦：提取幅度 (Amp) 和 相位 (Phase)
        amp = torch.abs(x_fft)
        phase = torch.angle(x_fft)
        
        # 3. 独立处理 (Dual-Branch Processing with Residual Learning)
        # 残差连接 (Input + Conv(Input)) 确保网络只学习"修正量"，更容易收敛
        amp_feature = self.amp_conv(amp) + amp
        phase_feature = self.phase_conv(phase) + phase
        
        # 4. 重建复数 (Polar -> Cartesian)
        # Euler formula: z = R * (cos(θ) + i*sin(θ))
        real = amp_feature * torch.cos(phase_feature)
        imag = amp_feature * torch.sin(phase_feature)
        x_fft_out = torch.complex(real, imag)
        
        # 5. IFFT 逆变换
        # s=x.shape[-2:] 强制输出尺寸与输入一致，处理奇数分辨率的边界情况
        output = torch.fft.irfft2(x_fft_out, s=x.shape[-2:], norm='backward')
        
        # 全局残差
        return output + x

class DualDomainBlock(nn.Module):
    """
    [核心架构] 自适应频空双域模块 (Adaptive Dual-Domain Block)
    
    Paper Method Description:
    A dual-path architecture that captures both local spatial features (via CNN) 
    and global frequency features (via FFT). A gated fusion mechanism dynamically 
    weighs the contribution of each domain based on the input content.
    """
    def __init__(self, in_channels, out_channels, padding=1):
        super(DualDomainBlock, self).__init__()
        
        # === 1. 空域分支 (Spatial Path) ===
        # 负责处理局部细节和邻域关系
        self.pad = nn.ReplicationPad2d(padding)
        self.spatial_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=0, bias=False)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        
        # === 2. 频域分支 (Frequency Path) ===
        # 负责处理全局光照一致性和频率噪声
        self.project = None
        if in_channels != out_channels:
            self.project = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        
        # 使用升级后的 幅度-相位 模块
        self.freq_block = FrequencySelectionBlock(out_channels)
        
        # === 3. 自适应门控融合 (Gated Fusion) ===
        # 输入是 spatial + freq，输出是一个 0~1 的权重图 (Attention Map)
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1),
            nn.Sigmoid() # 输出 0~1 的权重
        )
        
        # 降维与特征整合
        self.final_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        # === 空域计算 ===
        x_pad = self.pad(x)
        x_spatial = self.spatial_conv(x_pad)
        x_spatial = self.act(x_spatial)
        
        # === 频域计算 ===
        # 注意：频域通常不需要 padding，直接对原图做 FFT 效果最好
        x_freq_in = self.project(x) if self.project is not None else x
        x_freq = self.freq_block(x_freq_in)
        
        # === 自适应融合 ===
        # 拼接特征
        cat_feat = torch.cat([x_spatial, x_freq], dim=1)
        
        # 计算门控权重 alpha
        # alpha -> 1: 偏向空域 (细节丰富区域)
        # alpha -> 0: 偏向频域 (平滑区域/全局光照)
        alpha = self.fusion_gate(cat_feat)
        
        # 加权融合公式: F_out = alpha * F_spa + (1 - alpha) * F_freq
        fused = x_spatial * alpha + x_freq * (1 - alpha)
        
        # 最终映射
        out = self.final_conv(fused)
        
        # 残差连接
        return out + x_spatial