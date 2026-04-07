import torch
import torch.nn as nn
from einops import rearrange
from net.transformer_utils import *
import torch.fft

# ==========================================
# 创新模块：频率感知交互 (Frequency-Aware Interaction)
# ==========================================
class FrequencyInteraction(nn.Module):
    def __init__(self, dim):
        super(FrequencyInteraction, self).__init__()
        # 用来处理频域特征的轻量级 1x1 卷积
        # 输入是 dim (实部) + dim (虚部) = 2*dim
        self.freq_conv = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.Sigmoid() # 生成 0-1 的门控权重
        )

    # def forward(self, x, y):
    #     # x: Guide (Intensity) - 它是“老师”
    #     # y: Target (Color/HVI) - 它是“学生”，含有噪声
    #     B, C, H, W = x.shape

    #     # 1. FFT 变换 (Real FFT, 只需要一半的频率空间，节省一半计算量)
    #     # norm='ortho' 可以保证能量守恒，训练更稳定
    #     x_fft = torch.fft.rfft2(x, norm='ortho')
    #     y_fft = torch.fft.rfft2(y, norm='ortho')

    #     # 2. 拼接实部和虚部，作为特征通道
    #     # x_fft shape: [B, C, H, W/2+1]
    #     x_cat = torch.cat([x_fft.real, x_fft.imag], dim=1) # [B, 2C, H, W/2+1]
        
    #     # 3. 核心交互：利用亮度流(X)的频谱预测权重
    #     # 解释：如果亮度流在某个频率没能量，说明那是噪声，抑制它。
    #     freq_weight = self.freq_conv(x_cat) # [B, C, H, W/2+1]
        
    #     # 4. 作用于色彩流(Y)
    #     # 这里让 Y 的实部和虚部都受到同样的幅度抑制
    #     y_real = y_fft.real * freq_weight
    #     y_imag = y_fft.imag * freq_weight
        
    #     # 5. iFFT 逆变换回去
    #     y_fused = torch.complex(y_real, y_imag)
    #     y_out = torch.fft.irfft2(y_fused, s=(H, W), norm='ortho')
        
    #     return y_out
    def forward(self, x, y):
        B, C, H, W = x.shape
        
        # 【修改点 1：记录输入张量的原始精度 (FP32/FP16)】
        orig_dtype = x.dtype
        
        # 【修改点 2：强制转为 FP32 (float) 避开 PyTorch 混合精度下 FFT 崩溃的底层 Bug】
        x_fp32 = x.float()
        y_fp32 = y.float()

        # 1. FFT 变换 (在稳定的 FP32 精度下进行)
        x_fft = torch.fft.rfft2(x_fp32, norm='ortho')
        y_fft = torch.fft.rfft2(y_fp32, norm='ortho')

        # 2. 拼接实部和虚部
        x_cat = torch.cat([x_fft.real, x_fft.imag], dim=1) 
        
        # 为了适配 1x1 卷积层可能存在的精度要求，这里转回 orig_dtype 进行卷积，输出后再转回 FP32
        freq_weight = self.freq_conv(x_cat.to(orig_dtype)).float() 
        
        # 4. 作用于色彩流(Y)
        y_real = y_fft.real * freq_weight
        y_imag = y_fft.imag * freq_weight
        
        # 5. iFFT 逆变换回去
        y_fused = torch.complex(y_real, y_imag)
        y_out = torch.fft.irfft2(y_fused, s=(H, W), norm='ortho')
        
        # 【修改点 3：将最终结果转回其最开始的精度，无缝衔接外面的网络结构】
        return y_out.to(orig_dtype)

# ==========================================
# 改进后的 Cross Attention Block (FA-CAB)
# ==========================================
class FA_CAB(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(FA_CAB, self).__init__()
        # 保留原有的空间注意力 (为了保留结构信息)
        self.original_cab = CAB(dim, num_heads, bias)
        
        # 新增频域交互模块 (为了去噪)
        self.freq_interaction = FrequencyInteraction(dim)
        
        # 融合层
        self.fusion = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)

    def forward(self, x, y):
        # Path 1: 原来的空间交互
        spatial_out = self.original_cab(x, y)
        
        # Path 2: 频域交互
        freq_out = self.freq_interaction(x, y)
        
        # 融合两条路的结果
        out = self.fusion(torch.cat([spatial_out, freq_out], dim=1))
        return out


# 原作者的 CAB (保持不变，给 FA_CAB 调用)
class CAB(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(CAB, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, y):
        b, c, h, w = x.shape
        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = nn.functional.softmax(attn,dim=-1)
        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out

# Intensity Enhancement Layer (保持不变)
class IEL(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
        super(IEL, self).__init__()
        hidden_features = int(dim*ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)
        self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        self.Tanh = nn.Tanh()
    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.Tanh(self.dwconv1(x1)) + x1
        x2 = self.Tanh(self.dwconv2(x2)) + x2
        x = x1 * x2
        x = self.project_out(x)
        return x

# ==========================================
# 核心修改点：HV_LCA 使用新模块，I_LCA 保持原样
# ==========================================

# 色彩流交互：使用 FA_CAB (频域+空间)
class HV_LCA(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super(HV_LCA, self).__init__()
        self.gdfn = IEL(dim) 
        self.norm = LayerNorm(dim)
        # 【修改点】这里换成了 FA_CAB
        self.ffn = FA_CAB(dim, num_heads, bias) 
        
    def forward(self, x, y):
        # x: HVI特征 (Noisy), y: Intensity特征 (Clean)
        # 这里的 forward 逻辑是：y指导x
        x = x + self.ffn(y, x) # 注意传参顺序：y是guide，x是target
        x = self.gdfn(self.norm(x))
        return x
    
# 亮度流交互：保持原样 (只用空间)
class I_LCA(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super(I_LCA, self).__init__()
        self.norm = LayerNorm(dim)
        self.gdfn = IEL(dim)
        # 【保持原样】亮度流不需要频域去噪，用原来的 CAB 足够，省算力
        self.ffn = CAB(dim, num_heads, bias=bias)
        
    def forward(self, x, y):
        x = x + self.ffn(x, y)
        x = x + self.gdfn(self.norm(x)) 
        return x



















# import torch
# import torch.nn as nn
# from einops import rearrange
# from net.transformer_utils import *
# import torch.fft

# # ==========================================
# # 创新模块：频率感知交互 (Frequency-Aware Interaction)
# # ==========================================
# class FrequencyInteraction(nn.Module):
#     def __init__(self, dim):
#         super(FrequencyInteraction, self).__init__()
#         # 用来处理频域特征的轻量级 1x1 卷积
#         # 输入是 dim (实部) + dim (虚部) = 2*dim
#         self.freq_conv = nn.Sequential(
#             nn.Conv2d(dim * 2, dim, kernel_size=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(dim, dim, kernel_size=1),
#             nn.Sigmoid() # 生成 0-1 的门控权重
#         )

#     def forward(self, x, y):
#         # x: Guide (Intensity) - 它是“老师”
#         # y: Target (Color/HVI) - 它是“学生”，含有噪声
#         B, C, H, W = x.shape

#         # 1. FFT 变换 (Real FFT, 只需要一半的频率空间，节省一半计算量)
#         # norm='ortho' 可以保证能量守恒，训练更稳定
#         x_fft = torch.fft.rfft2(x, norm='ortho')
#         y_fft = torch.fft.rfft2(y, norm='ortho')

#         # 2. 拼接实部和虚部，作为特征通道
#         # x_fft shape: [B, C, H, W/2+1]
#         x_cat = torch.cat([x_fft.real, x_fft.imag], dim=1) # [B, 2C, H, W/2+1]
        
#         # 3. 核心交互：利用亮度流(X)的频谱预测权重
#         # 解释：如果亮度流在某个频率没能量，说明那是噪声，抑制它。
#         freq_weight = self.freq_conv(x_cat) # [B, C, H, W/2+1]
        
#         # 4. 作用于色彩流(Y)
#         # 这里让 Y 的实部和虚部都受到同样的幅度抑制
#         y_real = y_fft.real * freq_weight
#         y_imag = y_fft.imag * freq_weight
        
#         # 5. iFFT 逆变换回去
#         y_fused = torch.complex(y_real, y_imag)
#         y_out = torch.fft.irfft2(y_fused, s=(H, W), norm='ortho')
        
#         return y_out

# # ==========================================
# # 改进后的 Cross Attention Block (FA-CAB)
# # ==========================================
# class FA_CAB(nn.Module):
#     def __init__(self, dim, num_heads, bias):
#         super(FA_CAB, self).__init__()
#         # 保留原有的空间注意力 (为了保留结构信息)
#         self.original_cab = CAB(dim, num_heads, bias)
        
#         # 新增频域交互模块 (为了去噪)
#         self.freq_interaction = FrequencyInteraction(dim)
        
#         # 融合层
#         self.fusion = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)

#     def forward(self, x, y):
#         # Path 1: 原来的空间交互
#         spatial_out = self.original_cab(x, y)
        
#         # Path 2: 频域交互
#         freq_out = self.freq_interaction(x, y)
        
#         # 融合两条路的结果
#         out = self.fusion(torch.cat([spatial_out, freq_out], dim=1))
#         return out


# # 原作者的 CAB (保持不变，给 FA_CAB 调用)
# class CAB(nn.Module):
#     def __init__(self, dim, num_heads, bias):
#         super(CAB, self).__init__()
#         self.num_heads = num_heads
#         self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

#         self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
#         self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
#         self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
#         self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)
#         self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

#     def forward(self, x, y):
#         b, c, h, w = x.shape
#         q = self.q_dwconv(self.q(x))
#         kv = self.kv_dwconv(self.kv(y))
#         k, v = kv.chunk(2, dim=1)
#         q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
#         k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
#         v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
#         q = torch.nn.functional.normalize(q, dim=-1)
#         k = torch.nn.functional.normalize(k, dim=-1)
#         attn = (q @ k.transpose(-2, -1)) * self.temperature
#         attn = nn.functional.softmax(attn,dim=-1)
#         out = (attn @ v)
#         out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
#         out = self.project_out(out)
#         return out

# # Intensity Enhancement Layer (保持不变)
# class IEL(nn.Module):
#     def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
#         super(IEL, self).__init__()
#         hidden_features = int(dim*ffn_expansion_factor)
#         self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)
#         self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)
#         self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
#         self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
#         self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
#         self.Tanh = nn.Tanh()
#     def forward(self, x):
#         x = self.project_in(x)
#         x1, x2 = self.dwconv(x).chunk(2, dim=1)
#         x1 = self.Tanh(self.dwconv1(x1)) + x1
#         x2 = self.Tanh(self.dwconv2(x2)) + x2
#         x = x1 * x2
#         x = self.project_out(x)
#         return x

# # ==========================================
# # 核心修改点：HV_LCA 使用新模块，I_LCA 保持原样
# # ==========================================

# # 色彩流交互：使用 FA_CAB (频域+空间)
# class HV_LCA(nn.Module):
#     def __init__(self, dim, num_heads, bias=False):
#         super(HV_LCA, self).__init__()
#         self.gdfn = IEL(dim) 
#         self.norm = LayerNorm(dim)
#         # 【修改点】这里换成了 FA_CAB
#         self.ffn = FA_CAB(dim, num_heads, bias) 
        
#     def forward(self, x, y):
#         # x: HVI特征 (Noisy), y: Intensity特征 (Clean)
#         # 这里的 forward 逻辑是：y指导x
#         x = x + self.ffn(y, x) # 注意传参顺序：y是guide，x是target
#         x = self.gdfn(self.norm(x))
#         return x
    
# # 亮度流交互：保持原样 (只用空间)
# class I_LCA(nn.Module):
#     def __init__(self, dim, num_heads, bias=False):
#         super(I_LCA, self).__init__()
#         self.norm = LayerNorm(dim)
#         self.gdfn = IEL(dim)
#         # 【保持原样】亮度流不需要频域去噪，用原来的 CAB 足够，省算力
#         self.ffn = CAB(dim, num_heads, bias=bias)
        
#     def forward(self, x, y):
#         x = x + self.ffn(x, y)
#         x = x + self.gdfn(self.norm(x)) 
#         return x