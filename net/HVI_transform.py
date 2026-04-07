import torch
import torch.nn as nn
import torch.nn.functional as F

class Learnable_Ortho_Color_Space(nn.Module):
    def __init__(self, channels=3):
        super(Learnable_Ortho_Color_Space, self).__init__()
        
        # 1. 变换矩阵
        # 我们调整初始化顺序，让输出变成 [C1, C2, I] (符合 CIDNet 原始逻辑)
        # Row 0: Chroma 1 (U)
        # Row 1: Chroma 2 (V)
        # Row 2: Intensity (Y)
        self.transform = nn.Conv2d(3, 3, kernel_size=1, bias=False)
        
        # 初始化权重 (YUV顺序调整版)
        init_weights = torch.tensor([
            [-0.147, -0.289, 0.436], # U (Chroma 1)
            [0.615, -0.515, -0.100], # V (Chroma 2)
            [0.299, 0.587, 0.114]    # Y (Intensity) -> 放在最后！
        ]).view(3, 3, 1, 1)
        self.transform.weight.data = init_weights

        # 2. 动态门控
        self.denoise_gate = nn.Sequential(
            nn.Conv2d(1, 16, 1),
            nn.PReLU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )

    def physical_intensity_loss(self):
        """
        物理约束：保证第3个通道（Intensity）具有实际的光学物理意义
        """
        w = self.transform.weight.squeeze() # shape: [3, 3]
        I_weights = w[2, :] # 取出第3行（对应 Intensity 的 RGB 权重）
        
        # 约束1：权重之和应接近 1 (例如 0.299 + 0.587 + 0.114 = 1.0)
        sum_loss = F.l1_loss(torch.sum(I_weights), torch.tensor(1.0).to(w.device))
        
        # 约束2：权重必须为正数（RGB的亮度贡献不可能为负），利用 ReLU 惩罚负数
        pos_loss = torch.sum(F.relu(-I_weights))
        
        return sum_loss + pos_loss

    def orthogonal_loss(self):
        w = self.transform.weight.squeeze()
        gram = torch.mm(w, w.t())
        identity = torch.eye(3).to(w.device)
        return F.mse_loss(gram, identity)

    def forward_transform(self, img):
        # RGB -> [C1, C2, I]
        space = self.transform(img)
        
        C = space[:, 0:2, :, :]  # 前两个是色度
        I = space[:, 2:, :, :]   # 最后一个是亮度
        
        # 门控去噪
        gate = self.denoise_gate(I.detach())
        C_denoised = C * gate 
        
        # 关键修改：拼接顺序必须是 [C, I]，保证 I 在最后
        new_space = torch.cat([C_denoised, I], dim=1)
        return new_space

    def inverse_transform(self, new_space):
        # 逆变换 [C1, C2, I] -> RGB
        w = self.transform.weight.squeeze() # shape: [3, 3]
        
        # 【修改点：删掉 torch.inverse，直接用矩阵转置 .t()】
        # 理由：正交矩阵的逆等于其转置，避免了由于网络参数波动导致矩阵不可逆而直接崩溃的问题
        w_inv = w.t().view(3, 3, 1, 1)
        
        rgb = F.conv2d(new_space, w_inv)
        return rgb

    # def inverse_transform(self, new_space):
    #     # 逆变换 [C1, C2, I] -> RGB
    #     w = self.transform.weight.squeeze()
    #     # 求逆矩阵
    #     if new_space.size(0) > 1: # 简单防崩
    #          w_inv = torch.inverse(w).view(3, 3, 1, 1)
    #     else:
    #          w_inv = torch.inverse(w).view(3, 3, 1, 1)
             
    #     rgb = F.conv2d(new_space, w_inv)
    #     return rgb

class RGB_HVI(nn.Module):
    def __init__(self):
        super(RGB_HVI, self).__init__()
        self.locs = Learnable_Ortho_Color_Space()
        
    def HVIT(self, img):
        return self.locs.forward_transform(img)
    
    def PHVIT(self, img):
        return self.locs.inverse_transform(img)
    
    def get_space_loss(self):
        ortho_loss = self.locs.orthogonal_loss()
        phys_loss = self.locs.physical_intensity_loss()
        return ortho_loss, phys_loss
    # def get_ortho_loss(self):
    #     return self.locs.orthogonal_loss()



















# import torch
# import torch.nn as nn

# pi = 3.141592653589793

# class RGB_HVI(nn.Module):
#     def __init__(self):
#         super(RGB_HVI, self).__init__()
#         self.density_k = torch.nn.Parameter(torch.full([1],0.2)) # k is reciprocal to the paper mentioned
#         self.gated = False
#         self.gated2= False
#         self.alpha = 1.0
#         self.alpha_s = 1.3
#         self.this_k = 0
        
#     def HVIT(self, img):
#         eps = 1e-8
#         device = img.device
#         dtypes = img.dtype
#         hue = torch.Tensor(img.shape[0], img.shape[2], img.shape[3]).to(device).to(dtypes)
#         value = img.max(1)[0].to(dtypes)
#         img_min = img.min(1)[0].to(dtypes)
#         hue[img[:,2]==value] = 4.0 + ( (img[:,0]-img[:,1]) / (value - img_min + eps)) [img[:,2]==value]
#         hue[img[:,1]==value] = 2.0 + ( (img[:,2]-img[:,0]) / (value - img_min + eps)) [img[:,1]==value]
#         hue[img[:,0]==value] = (0.0 + ((img[:,1]-img[:,2]) / (value - img_min + eps)) [img[:,0]==value]) % 6

#         hue[img.min(1)[0]==value] = 0.0
#         hue = hue/6.0

#         saturation = (value - img_min ) / (value + eps )
#         saturation[value==0] = 0

#         hue = hue.unsqueeze(1)
#         saturation = saturation.unsqueeze(1)
#         value = value.unsqueeze(1)
        
#         k = self.density_k
#         self.this_k = k.item()
        
#         color_sensitive = ((value * 0.5 * pi).sin() + eps).pow(k)
#         ch = (2.0 * pi * hue).cos()
#         cv = (2.0 * pi * hue).sin()
#         H = color_sensitive * saturation * ch
#         V = color_sensitive * saturation * cv
#         I = value
#         xyz = torch.cat([H, V, I],dim=1)
#         return xyz
    
#     def PHVIT(self, img):
#         eps = 1e-8
#         H,V,I = img[:,0,:,:],img[:,1,:,:],img[:,2,:,:]
        
#         # clip
#         H = torch.clamp(H,-1,1)
#         V = torch.clamp(V,-1,1)
#         I = torch.clamp(I,0,1)
        
#         v = I
#         k = self.this_k
#         color_sensitive = ((v * 0.5 * pi).sin() + eps).pow(k)
#         H = (H) / (color_sensitive + eps)
#         V = (V) / (color_sensitive + eps)
#         H = torch.clamp(H,-1,1)
#         V = torch.clamp(V,-1,1)
#         h = torch.atan2(V + eps,H + eps) / (2*pi)
#         h = h%1
#         s = torch.sqrt(H**2 + V**2 + eps)
        
#         if self.gated:
#             s = s * self.alpha_s
        
#         s = torch.clamp(s,0,1)
#         v = torch.clamp(v,0,1)
        
#         r = torch.zeros_like(h)
#         g = torch.zeros_like(h)
#         b = torch.zeros_like(h)
        
#         hi = torch.floor(h * 6.0)
#         f = h * 6.0 - hi
#         p = v * (1. - s)
#         q = v * (1. - (f * s))
#         t = v * (1. - ((1. - f) * s))
        
#         hi0 = hi==0
#         hi1 = hi==1
#         hi2 = hi==2
#         hi3 = hi==3
#         hi4 = hi==4
#         hi5 = hi==5
        
#         r[hi0] = v[hi0]
#         g[hi0] = t[hi0]
#         b[hi0] = p[hi0]
        
#         r[hi1] = q[hi1]
#         g[hi1] = v[hi1]
#         b[hi1] = p[hi1]
        
#         r[hi2] = p[hi2]
#         g[hi2] = v[hi2]
#         b[hi2] = t[hi2]
        
#         r[hi3] = p[hi3]
#         g[hi3] = q[hi3]
#         b[hi3] = v[hi3]
        
#         r[hi4] = t[hi4]
#         g[hi4] = p[hi4]
#         b[hi4] = v[hi4]
        
#         r[hi5] = v[hi5]
#         g[hi5] = p[hi5]
#         b[hi5] = q[hi5]
                
#         r = r.unsqueeze(1)
#         g = g.unsqueeze(1)
#         b = b.unsqueeze(1)
#         rgb = torch.cat([r, g, b], dim=1)
#         if self.gated2:
#             rgb = rgb * self.alpha
#         return rgb
