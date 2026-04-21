import os
# 指定GPU，根据你的环境修改
os.environ['CUDA_VISIBLE_DEVICES'] = '0' 
import argparse
from tqdm import tqdm
from data.data import *
from torchvision import transforms
from torch.utils.data import DataLoader
from net.CIDNet import CIDNet
import torch

def eval(model, testing_data_loader, model_path, output_folder, norm_size=True, LOL=False, v2=False, unpaired=False, alpha=1.0, gamma=1.0):
    torch.set_grad_enabled(False)
    
    print(f"===> Loading weights from: {model_path}")
    # 加载权重
    try:
        model.load_state_dict(torch.load(model_path, map_location=lambda storage, loc: storage))
        print('===> Pre-trained model is loaded successfully.')
    except Exception as e:
        print(f"!!! Error loading model: {e}")
        print("请检查：1. duala_domain.py 是否切换到了正确的模式？ 2. 权重路径是否正确？")
        return

    model.eval()
    print('===> Start Evaluation...')
    
    # if LOL:
    #     model.trans.gated = True
    # elif v2:
    #     model.trans.gated2 = True
    #     model.trans.alpha = alpha
    # elif unpaired:
    #     model.trans.gated2 = True
    #     model.trans.alpha = alpha
        
    for batch in tqdm(testing_data_loader):
        with torch.no_grad():
            if norm_size:
                input, name = batch[0], batch[1]
            else:
                input, name, h, w = batch[0], batch[1], batch[2], batch[3]
            
            input = input.cuda()
            # 模型推理
            output = model(input**gamma) 
            
        if not os.path.exists(output_folder):          
            os.makedirs(output_folder, exist_ok=True) # 使用 makedirs 更安全
            
        output = torch.clamp(output.cuda(), 0, 1).cuda()
        if not norm_size:
            output = output[:, :, :h, :w]
        
        output_img = transforms.ToPILImage()(output.squeeze(0))
        # 保存结果
        output_img.save(os.path.join(output_folder, name[0]))
        torch.cuda.empty_cache()
        
    print(f'===> End evaluation. Results saved to {output_folder}')
    
    # # 复原标记位，防止影响后续（如果有的话）
    # if LOL:
    #     model.trans.gated = False
    # elif v2:
    #     model.trans.gated2 = False
    # torch.set_grad_enabled(True)
    
if __name__ == '__main__':
    
    eval_parser = argparse.ArgumentParser(description='Eval')
    # 数据集选择
    eval_parser.add_argument('--perc', action='store_true', help='trained with perceptual loss')
    eval_parser.add_argument('--lol', action='store_true', help='output lolv1 dataset')
    eval_parser.add_argument('--lol_v2_real', action='store_true', help='output lol_v2_real dataset')
    eval_parser.add_argument('--lol_v2_syn', action='store_true', help='output lol_v2_syn dataset')
    eval_parser.add_argument('--SICE_grad', action='store_true', help='output SICE_grad dataset')
    eval_parser.add_argument('--SICE_mix', action='store_true', help='output SICE_mix dataset')
    eval_parser.add_argument('--fivek', action='store_true', help='output FiveK dataset')

    # 指标相关
    eval_parser.add_argument('--best_GT_mean', action='store_true', help='output lol_v2_real dataset best_GT_mean')
    eval_parser.add_argument('--best_PSNR', action='store_true', help='output lol_v2_real dataset best_PSNR')
    eval_parser.add_argument('--best_SSIM', action='store_true', help='output lol_v2_real dataset best_SSIM')

    # 自定义数据集
    eval_parser.add_argument('--custome', action='store_true', help='output custome dataset')
    # eval_parser.add_argument('--custome_path', type=str, default='datasets/LOLv2/Real_captured/Test/Low')   #这是v2-real图片
    eval_parser.add_argument('--custome_path', type=str, default='datasets/LOLv2/Synthetic/Test/Low')   #这是v2-syn图片
    # v2测试集（100张图片） datasets/LOLv2/Real_captured/Test/Low
    # 自选测试集 D:/python-wenjian/python_wen_jian/00-GitHub/HVI-CIDNet-master/img_test/low

    # 无配对数据集
    eval_parser.add_argument('--unpaired', action='store_true', help='output unpaired dataset') 
    eval_parser.add_argument('--DICM', action='store_true', help='output DICM dataset')
    eval_parser.add_argument('--LIME', action='store_true', help='output LIME dataset')
    eval_parser.add_argument('--MEF', action='store_true', help='output MEF dataset')
    eval_parser.add_argument('--NPE', action='store_true', help='output NPE dataset')
    eval_parser.add_argument('--VV', action='store_true', help='output VV dataset')
    
    # 参数
    eval_parser.add_argument('--alpha', type=float, default=1.0)
    eval_parser.add_argument('--gamma', type=float, default=1.0)
    eval_parser.add_argument('--unpaired_weights', type=str, default='weights/train/epoch_515.pth') 

    # [新增关键参数] 强制指定模型权重路径
    eval_parser.add_argument('--checkpoint', type=str, default=None, help='【重要】指定你自己训练好的新模型权重路径 (.pth)')

    ep = eval_parser.parse_args()

    cuda = True
    if cuda and not torch.cuda.is_available():
        raise Exception("No GPU found, or need to change CUDA_VISIBLE_DEVICES number")
    
    if not os.path.exists('./output'):          
            os.mkdir('./output')  
    
    norm_size = True
    num_workers = 1
    alpha = None
    
    # ================= 设置数据集和默认权重 =================
    if ep.lol:
        eval_data = DataLoader(dataset=get_eval_set("./datasets/LOLdataset/eval15/low"), num_workers=num_workers, batch_size=1, shuffle=False)
        output_folder = './output/LOLv1/'
        weight_path = './weights/LOLv1/w_perc.pth' if ep.perc else './weights/LOLv1/wo_perc.pth'
            
    elif ep.lol_v2_real:
        eval_data = DataLoader(dataset=get_eval_set("./datasets/LOLv2/Real_captured/Test/Low"), num_workers=num_workers, batch_size=1, shuffle=False)
        output_folder = './output/LOLv2_real/'
        if ep.best_GT_mean:
            weight_path = './weights/LOLv2_real/w_perc.pth'; alpha = 0.84
        elif ep.best_PSNR:
            weight_path = './weights/LOLv2_real/best_PSNR.pth'; alpha = 0.8
        elif ep.best_SSIM:
            weight_path = './weights/LOLv2_real/best_SSIM.pth'; alpha = 0.82
        else:
            # 默认
            weight_path = './weights/LOLv2_real/w_perc.pth' 
            
    elif ep.lol_v2_syn:
        eval_data = DataLoader(dataset=get_eval_set("./datasets/LOLv2/Synthetic/Test/Low"), num_workers=num_workers, batch_size=1, shuffle=False)
        output_folder = './output/LOLv2_syn/'
        # weight_path = './weights/LOLv2_syn/w_perc.pth' if ep.perc else './weights/LOLv2_syn/wo_perc.pth'
        weight_path = ep.unpaired_weights # 或者默认的别的路径
            
    elif ep.SICE_grad:
        eval_data = DataLoader(dataset=get_SICE_eval_set("./datasets/SICE/SICE_Grad"), num_workers=num_workers, batch_size=1, shuffle=False)
        output_folder = './output/SICE_grad/'; weight_path = './weights/SICE.pth'; norm_size = False
        
    elif ep.SICE_mix:
        eval_data = DataLoader(dataset=get_SICE_eval_set("./datasets/SICE/SICE_Mix"), num_workers=num_workers, batch_size=1, shuffle=False)
        output_folder = './output/SICE_mix/'; weight_path = './weights/SICE.pth'; norm_size = False
        
    elif ep.fivek:
        eval_data = DataLoader(dataset=get_SICE_eval_set("./datasets/FiveK/test/input"), num_workers=num_workers, batch_size=1, shuffle=False)
        output_folder = './output/fivek/'; weight_path = './weights/fivek.pth'; norm_size = False
    
    elif ep.custome: # 把 custome 提出来单独做一个分支
        eval_data = DataLoader(dataset=get_SICE_eval_set(ep.custome_path), num_workers=num_workers, batch_size=1, shuffle=False)
        output_folder = './output/custome-4-21/3-22/LPIPS'
        # alpha = 0.8
        norm_size = False
        weight_path = ep.unpaired_weights # 或者默认的别的路径
    
    elif ep.unpaired: 
        # ... (保持原来的 unpaired 逻辑)
        if ep.DICM: eval_data = DataLoader(dataset=get_SICE_eval_set("./datasets/DICM"), num_workers=num_workers, batch_size=1, shuffle=False); output_folder = './output/DICM/'
        elif ep.LIME: eval_data = DataLoader(dataset=get_SICE_eval_set("./datasets/LIME"), num_workers=num_workers, batch_size=1, shuffle=False); output_folder = './output/LIME/'
        elif ep.MEF: eval_data = DataLoader(dataset=get_SICE_eval_set("./datasets/MEF"), num_workers=num_workers, batch_size=1, shuffle=False); output_folder = './output/MEF/'
        elif ep.NPE: eval_data = DataLoader(dataset=get_SICE_eval_set("./datasets/NPE"), num_workers=num_workers, batch_size=1, shuffle=False); output_folder = './output/NPE/'
        elif ep.VV: eval_data = DataLoader(dataset=get_SICE_eval_set("./datasets/VV"), num_workers=num_workers, batch_size=1, shuffle=False); output_folder = './output/VV/'
        elif ep.custome: eval_data = DataLoader(dataset=get_SICE_eval_set(ep.custome_path), num_workers=num_workers, batch_size=1, shuffle=False); output_folder = './output/custome-4-06/PSNR'
        alpha = ep.alpha; norm_size = False
        weight_path = ep.unpaired_weights
        
    # ================= [修改核心] 覆盖默认权重 =================
    if ep.checkpoint is not None:
        print(f"*** Overriding weight path with user checkpoint: {ep.checkpoint} ***")
        weight_path = ep.checkpoint
    # ==========================================================

    # 初始化模型 (此时 CIDNet 会调用 duala_domain.py 的当前配置)
    eval_net = CIDNet().cuda()
    
    # 开始评估
    eval(eval_net, eval_data, weight_path, output_folder, norm_size=norm_size, LOL=ep.lol, v2=ep.lol_v2_real, unpaired=ep.unpaired, alpha=alpha, gamma=ep.gamma)



