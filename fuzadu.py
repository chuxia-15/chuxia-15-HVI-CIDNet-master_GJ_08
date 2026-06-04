import torch
from thop import profile
from thop import clever_format

# ---------------------- 1. 导入你的模型 ----------------------
# 这里改成你自己的模型类
# from your_model_file import YourModel  # 比如 from model import RetinexMamba
from net.CIDNet import CIDNet

# ---------------------- 2. 初始化模型和输入 ----------------------
model = CIDNet()  # 实例化你的模型
# 输入尺寸必须和你论文里实验用的一致！
# 比如论文里输入是 3通道、256×256 的图像：
input_tensor = torch.randn(1, 3, 256, 256)  # batch_size=1，和实际推理一致

# ---------------------- 3. 统计Params和FLOPs ----------------------
flops, params = profile(model, inputs=(input_tensor,), verbose=False)

# 转换成论文里常用的单位：Params/M、FLOPs/G
params_M = params / 1e6  # 百万
flops_G = flops / 1e9    # 十亿

# 也可以用clever_format自动格式化（比如变成4.59M、42.82G这种）
flops, params = clever_format([flops, params], "%.2f")

# ---------------------- 4. 打印结果 ----------------------
print(f"Params: {params_M:.2f} M")
print(f"FLOPs: {flops_G:.2f} G")
print(f"格式化输出：Params={params}, FLOPs={flops}")
# 格式化输出：Params=2.25M, FLOPs=8.59G