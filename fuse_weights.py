import torch

# 加载三个巅峰时刻的权重
w_psnr = torch.load('./weights/train/epoch_180.pth')
w_ssim = torch.load('./weights/train/epoch_300.pth')
w_lpips = torch.load('./weights/train/epoch_400.pth')

w_fused = {}
for key in w_psnr.keys():
    # 按照比例融合：比如 40% 取 PSNR最好，20% 取 SSIM最好，40% 取 LPIPS最好
    w_fused[key] = w_psnr[key] * 0.4 + w_ssim[key] * 0.2 + w_lpips[key] * 0.4

# 保存终极权重
torch.save(w_fused, './weights/train/best_fused_model.pth')
print("融合完成！")



# 该技术叫 SWA (Stochastic Weight Averaging，随机权重平均)。
# 原理：由于网络处于平缓的谷底，将不同偏好的 Epoch 权重（参数矩阵）直接按比例相加求平均，往往能奇迹般地中和两者的优点！