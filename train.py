import os
import torch
import random
from torchvision import transforms
import torch.optim as optim
import torch.backends.cudnn as cudnn
import numpy as np
from torch.utils.data import DataLoader
from net.CIDNet import CIDNet
from data.options import option
from measure import metrics
from eval import eval
from data.data import *
from loss.losses import *
from data.scheduler import *
from tqdm import tqdm
from datetime import datetime
from Teacher.net.TCIDNet import TCIDNet

opt = option().parse_args()

def seed_torch():
    seed = random.randint(1, 1000000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
def train_init():
    seed_torch()
    cudnn.benchmark = True
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    cuda = opt.gpu_mode
    if cuda and not torch.cuda.is_available():
        raise Exception("No GPU found, please run without --cuda")
    
# TODO : TCIDNet
# def build_teacher():
#     print('===> Building Teacher model ')
#     # 1. 实例化老师模型
#     teacher = TCIDNet().cuda() # 老师模型类名
    
#     # 2. 加载老师的预训练权重
#     teacher.load_state_dict(torch.load('Teacher/best_PSNR.pth'))
    
#     # 3. 冻结老师模型 (绝对不参与训练)
#     teacher.eval()
#     for param in teacher.parameters():
#         param.requires_grad = False
        
#     return teacher
# 定义一个全局字典，用来存放老师的中间特征
teacher_features = {}
def get_activation(name):
    # 这是一个 Hook 函数，它会在老师模型经过特定层时，把输出抓取下来
    def hook(model, input, output):
        teacher_features[name] = output.detach()
    return hook

def rgb_freq_amplitude_loss(img_S, img_T):
    """
    分通道图像级频域振幅蒸馏 Loss (Channel-wise FAD)
    """
    # 【改动1：删除了转灰度的代码，直接保留 B, 3, H, W 形状】
    
    # 1. 直接对 RGB 三个通道分别进行 2D 傅里叶变换
    # rfft2 会自动在最后两个维度 (H, W) 上操作，保留通道维度独立
    fft_S = torch.fft.rfft2(img_S, norm='ortho') 
    fft_T = torch.fft.rfft2(img_T, norm='ortho')
    
    # 2. 计算振幅 (Amplitude)，加入 1e-8 防止纯黑区域求导 NaN
    # 现在的 amp_S 形状依然是[B, 3, H, W/2+1]
    amp_S = torch.sqrt(fft_S.real**2 + fft_S.imag**2 + 1e-8)
    amp_T = torch.sqrt(fft_T.real**2 + fft_T.imag**2 + 1e-8)
    
    # 3. Log 压缩，平衡高频（极小）和低频（极大）的能量差
    log_amp_S = torch.log1p(amp_S)
    log_amp_T = torch.log1p(amp_T)
    
    # 4. L1 Loss 此时会同时约束三个通道的频率分布
    loss_kd = F.l1_loss(log_amp_S, log_amp_T)
    
    return loss_kd
# def rgb_freq_amplitude_loss(img_S, img_T):
#     """
#     图像级频域振幅蒸馏 Loss
#     img_S: 学生模型最终输出的 RGB 图像 (B, 3, H, W)
#     img_T: 老师模型输出的 RGB 图像，或者直接是 GT 原图 (B, 3, H, W)
#     """
#     # 1. 图像转灰度 (提取全局纹理和结构，去除颜色干扰)
#     # 因为 RGB 转灰度的标准公式是: 0.299*R + 0.587*G + 0.114*B
#     # 这里我们为了快速计算，可以直接按通道求平均
#     gray_S = torch.mean(img_S, dim=1, keepdim=True)
#     gray_T = torch.mean(img_T, dim=1, keepdim=True)
    
#     # 2. 对灰度图进行傅里叶变换
#     fft_S = torch.fft.rfft2(gray_S, norm='ortho')
#     fft_T = torch.fft.rfft2(gray_T, norm='ortho')
    
#     # # 3. 提取振幅谱
#     # amp_S = torch.abs(fft_S)
#     # amp_T = torch.abs(fft_T)
#     # 【修改点：替换原来的 torch.abs()】
#     # 展开复数求模，并加上 1e-8 防止梯度奇点
#     amp_S = torch.sqrt(fft_S.real**2 + fft_S.imag**2 + 1e-8)
#     amp_T = torch.sqrt(fft_T.real**2 + fft_T.imag**2 + 1e-8)
    
#     # 4. 加上 Log 压缩，防止低频能量过大淹没高频细节
#     # torch.log1p 等价于 ln(1 + x)
#     log_amp_S = torch.log1p(amp_S)
#     log_amp_T = torch.log1p(amp_T)
    
#     # 5. 计算 L1 Loss，强迫学生的输出图片在纹理/频率分布上与老师一致
#     loss_kd = F.l1_loss(log_amp_S, log_amp_T)
    
#     return loss_kd

def low_freq_l1_loss(pred, target, kernel_size=11):
    """
    低频 L1 损失：通过均值池化过滤掉高频边缘，只约束全局亮度和色彩。
    这样既能锚定全局颜色（拉高 PSNR），又不会因为数据集的像素错位而导致图像模糊（保住 LPIPS）。
    """
    # 对输出和目标分别做平均池化（相当于低通滤波）
    padding = kernel_size // 2
    pred_low = F.avg_pool2d(pred, kernel_size, stride=1, padding=padding)
    target_low = F.avg_pool2d(target, kernel_size, stride=1, padding=padding)
    
    # 在低频图像上计算 L1 损失
    return F.l1_loss(pred_low, target_low)

def color_angle_loss(pred, target):
    """
    色彩夹角损失 (余弦相似度)：
    将 RGB 视为三维向量，只约束颜色方向，完全不破坏高频锐度和细节。
    """
    # 加上 eps 防止除以 0
    eps = 1e-8
    pred_norm = pred / (torch.norm(pred, dim=1, keepdim=True) + eps)
    target_norm = target / (torch.norm(target, dim=1, keepdim=True) + eps)
    
    # 计算余弦相似度 (1 代表完全同向/同色，-1 代表反向)
    cos_sim = torch.sum(pred_norm * target_norm, dim=1)
    
    # 我们希望 cos_sim 趋近于 1，所以 loss 为 1 - mean(cos_sim)
    return torch.mean(1.0 - cos_sim)

def train(epoch):
    model.train()
    loss_print = 0
    pic_cnt = 0
    loss_last_10 = 0
    pic_last_10 = 0
    train_len = len(training_data_loader)
    iter = 0
    torch.autograd.set_detect_anomaly(opt.grad_detect)
    for batch in tqdm(training_data_loader):
        im1, im2, path1, path2 = batch[0], batch[1], batch[2], batch[3]
        im1 = im1.cuda()
        im2 = im2.cuda()
        
# ================== 1. 老师模型生成指导目标 ==================
        # with torch.no_grad():
        #     # 这里你可以选择老师的输出，但我还是强烈建议你先用 im2 (GT原图) 试试！
        #     # 如果用老师：
        #     # teacher_output_rgb = teacher_model(im1)
        #     # target_img = teacher_output_rgb.detach()
            
        #     # 如果用 GT (这是最稳的，绝对不会掉指标)：
        target_img = im2 
            
        # ================== 2. 学生模型“完全自由”地跑完整个流程 ==================
        if opt.gamma:
            gamma = random.randint(opt.start_gamma,opt.end_gamma) / 100.0
            output_rgb = model(im1 ** gamma)  # 学生跑完了，只拿最终的 RGB
        else:
            output_rgb = model(im1)  
            
        gt_rgb = im2

        # === 3. 原有的 HVI 和 RGB Loss 计算 (保持不变) ===
        output_hvi = model.HVIT(output_rgb)
        gt_hvi = model.HVIT(gt_rgb)
        loss_hvi = L1_loss(output_hvi, gt_hvi) + D_loss(output_hvi, gt_hvi) + E_loss(output_hvi, gt_hvi) + opt.P_weight * P_loss(output_hvi, gt_hvi)[0]
        loss_rgb = L1_loss(output_rgb, gt_rgb) + D_loss(output_rgb, gt_rgb) + E_loss(output_rgb, gt_rgb) + opt.P_weight * P_loss(output_rgb, gt_rgb)[0]
        
        # ================== 4. 你的全新创新点：图像级频域蒸馏 ==================
        # 用学生跑出来的最终图片，去对比目标图片(GT或老师输出)的频域特征！
        loss_kd = rgb_freq_amplitude_loss(output_rgb, target_img)

        # ================== 5. 你新增的正交损失 ==================
        # ortho_loss = model.trans.get_ortho_loss() 
        ortho_loss, phys_loss = model.trans.get_space_loss() 
        
        # ================== [重点修改] 低频与色彩防偏约束 ==================
        # 1. 扩大 kernel_size 到 31！让它成为“真正的”超低频滤波器，彻底无视错位！
        loss_low_freq = low_freq_l1_loss(output_rgb, gt_rgb, kernel_size=31)
        # 2. 新增颜色夹角损失
        loss_color = color_angle_loss(output_rgb, gt_rgb)

        # ================== 6. 总 Loss 融合 ==================
        KD_weight = 0.05      # 可以从小权重开始试
        # ortho_weight = 0.01  # 保持稳定  0.01~0.5之间都可
        phys_weight = 0.05   # 新增物理约束的权重
        color_weight = 0.5   # 强力锁死颜色不偏移
        # 正交矩阵：只在前期引导色彩空间基底，后期迅速让位
        current_ortho_weight = 0.5 * (0.98 ** epoch) 

        # 低频 L1：前 200 轮保持 1.0 全力拉升 PSNR；200 轮后逐渐衰减，让 LPIPS 放飞自我
        if epoch < 200:
            current_low_freq_weight = 1.0
        else:
            current_low_freq_weight = 1.0 * (0.99 ** (epoch - 200))

        loss = loss_rgb + opt.HVI_weight * loss_hvi +current_ortho_weight * ortho_loss + phys_weight * phys_loss + \
               KD_weight * loss_kd + current_low_freq_weight * loss_low_freq + color_weight * loss_color

        # loss = loss_rgb + opt.HVI_weight * loss_hvi + current_ortho_weight * ortho_loss + phys_weight * phys_loss + KD_weight * loss_kd
        # loss = loss_rgb + opt.HVI_weight * loss_hvi + ortho_weight * ortho_loss +  KD_weight * loss_kd
        iter += 1
        
        if opt.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01, norm_type=2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        loss_print = loss_print + loss.item()
        loss_last_10 = loss_last_10 + loss.item()
        pic_cnt += 1
        pic_last_10 += 1
        if iter == train_len:
            print("===> Epoch[{}]: Loss: {:.4f} || Learning rate: lr={}.".format(epoch,
                loss_last_10/pic_last_10, optimizer.param_groups[0]['lr']))
            loss_last_10 = 0
            pic_last_10 = 0
            output_img = transforms.ToPILImage()((output_rgb)[0].squeeze(0))
            gt_img = transforms.ToPILImage()((gt_rgb)[0].squeeze(0))
            if not os.path.exists(opt.val_folder+'training'):          
                os.mkdir(opt.val_folder+'training') 
            output_img.save(opt.val_folder+'training/test.png')
            gt_img.save(opt.val_folder+'training/gt.png')
    return loss_print, pic_cnt
                

def checkpoint(epoch):
    if not os.path.exists("./weights"):          
        os.mkdir("./weights") 
    if not os.path.exists("./weights/train"):          
        os.mkdir("./weights/train")  
    model_out_path = "./weights/train/epoch_{}.pth".format(epoch)
    torch.save(model.state_dict(), model_out_path)
    print("Checkpoint saved to {}".format(model_out_path))
    return model_out_path
    
def load_datasets():
    print(f'===> Loading datasets: {opt.dataset}')
    if opt.dataset == 'lol_v1':
        train_set = get_lol_training_set(opt.data_train_lol_v1,size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_lol_v1)
        
    elif opt.dataset == 'lol_blur':
        train_set = get_training_set_blur(opt.data_train_lol_blur,size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_lol_blur)

    elif opt.dataset == 'lolv2_real':
        train_set = get_lol_v2_training_set(opt.data_train_lolv2_real,size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_lolv2_real)
        
    elif opt.dataset == 'lolv2_syn':
        train_set = get_lol_v2_syn_training_set(opt.data_train_lolv2_syn,size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_lolv2_syn)
    
    elif opt.dataset == 'SID':
        train_set = get_SID_training_set(opt.data_train_SID,size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_SID)
        
    elif opt.dataset == 'SICE_mix':
        train_set = get_SICE_training_set(opt.data_train_SICE,size=opt.cropSize)
        test_set = get_SICE_eval_set(opt.data_val_SICE_mix)
        
    elif opt.dataset == 'SICE_grad':
        train_set = get_SICE_training_set(opt.data_train_SICE,size=opt.cropSize)
        test_set = get_SICE_eval_set(opt.data_val_SICE_grad)
        
    elif opt.dataset == 'fivek':
        train_set = get_fivek_training_set(opt.data_train_fivek,size=opt.cropSize)
        test_set = get_fivek_eval_set(opt.data_val_fivek)
    else:
        raise Exception("should choose a dataset")
    
    training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads, batch_size=opt.batchSize, shuffle=opt.shuffle)
    testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)
    return training_data_loader, testing_data_loader

def build_model():
    print('===> Building model ')
    model = CIDNet().cuda()
    if opt.start_epoch > 0:
        pth = f"./weights/train/epoch_{opt.start_epoch}.pth"
        model.load_state_dict(torch.load(pth, map_location=lambda storage, loc: storage))
    return model

def make_scheduler():
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)      
    if opt.cos_restart_cyclic:
        if opt.start_warmup:
            scheduler_step = CosineAnnealingRestartCyclicLR(optimizer=optimizer, periods=[(opt.nEpochs//4)-opt.warmup_epochs, (opt.nEpochs*3)//4], restart_weights=[1,1],eta_mins=[0.0002,0.0000001])
            scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=opt.warmup_epochs, after_scheduler=scheduler_step)
        else:
            scheduler = CosineAnnealingRestartCyclicLR(optimizer=optimizer, periods=[opt.nEpochs//4, (opt.nEpochs*3)//4], restart_weights=[1,1],eta_mins=[0.0002,0.0000001])
    elif opt.cos_restart:
        if opt.start_warmup:
            scheduler_step = CosineAnnealingRestartLR(optimizer=optimizer, periods=[opt.nEpochs - opt.warmup_epochs - opt.start_epoch], restart_weights=[1],eta_min=1e-7)
            scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=opt.warmup_epochs, after_scheduler=scheduler_step)
        else:
            scheduler = CosineAnnealingRestartLR(optimizer=optimizer, periods=[opt.nEpochs - opt.start_epoch], restart_weights=[1],eta_min=1e-7)
    else:
        raise Exception("should choose a scheduler")
    return optimizer,scheduler

def init_loss():
    L1_weight   = opt.L1_weight
    D_weight    = opt.D_weight 
    E_weight    = opt.E_weight 
    P_weight    = 1.0
    
    L1_loss= L1Loss(loss_weight=L1_weight, reduction='mean').cuda()
    D_loss = SSIM(weight=D_weight).cuda()
    E_loss = EdgeLoss(loss_weight=E_weight).cuda()
    P_loss = PerceptualLoss({'conv1_2': 1, 'conv2_2': 1,'conv3_4': 1,'conv4_4': 1}, perceptual_weight = P_weight ,criterion='mse').cuda()
    return L1_loss,P_loss,E_loss,D_loss

if __name__ == '__main__':  
    
    '''
    preparision
    '''
    train_init()
    training_data_loader, testing_data_loader = load_datasets()
    model = build_model()
    optimizer,scheduler = make_scheduler()
    L1_loss,P_loss,E_loss,D_loss = init_loss()
    
    start_epoch=0
    if opt.start_epoch > 0:
        start_epoch = opt.start_epoch
    if not os.path.exists(opt.val_folder):          
        os.mkdir(opt.val_folder) 

    # 提前解析好路径变量
    norm_size = True
    if opt.dataset == 'lol_v1':
        output_folder = 'LOLv1/'; label_dir = opt.data_valgt_lol_v1
    elif opt.dataset == 'lolv2_real':
        output_folder = 'LOLv2_real/'; label_dir = opt.data_valgt_lolv2_real
    elif opt.dataset == 'lolv2_syn':
        output_folder = 'LOLv2_syn/'; label_dir = opt.data_valgt_lolv2_syn
    elif opt.dataset == 'lol_blur':
        output_folder = 'LOL_blur/'; label_dir = opt.data_valgt_lol_blur
    elif opt.dataset == 'SID':
        output_folder = 'SID/'; label_dir = opt.data_valgt_SID; npy = True
    elif opt.dataset == 'SICE_mix':
        output_folder = 'SICE_mix/'; label_dir = opt.data_valgt_SICE_mix; norm_size = False
    elif opt.dataset == 'SICE_grad':
        output_folder = 'SICE_grad/'; label_dir = opt.data_valgt_SICE_grad; norm_size = False
    elif opt.dataset == 'fivek':
        output_folder = 'fivek/'; label_dir = opt.data_valgt_fivek; norm_size = False
    else:
        output_folder = opt.dataset + '/'; label_dir = ''

    im_dir = opt.val_folder + output_folder + '*.png'
    is_lol_v1 = (opt.dataset == 'lol_v1')
    is_lolv2_real = (opt.dataset == 'lolv2_real')

    # ================= 第一阶段：纯训练，只保存权重，不验证 =================
    print(f"\n========== 开始训练 (Total Epochs: {opt.nEpochs}) ==========")
    for epoch in range(start_epoch+1, opt.nEpochs + start_epoch + 1):
        epoch_loss, pic_num = train(epoch)
        scheduler.step()

        # 按照 save_freq 保存权重，或者到达最后一轮时强制保存
        if epoch % opt.save_freq == 0 or epoch == (opt.nEpochs + start_epoch):
            checkpoint(epoch)
            
        torch.cuda.empty_cache()

    # ================= 第二阶段：训练全部结束后，统一离线验证 =================
    print("\n========== 训练结束，开始统一验证已保存的模型 ==========")
    psnr_list =[]
    ssim_list = []
    lpips_list = []
    evaluated_epochs =[]

    for epoch in range(start_epoch+1, opt.nEpochs + start_epoch + 1):
        if epoch % opt.save_freq == 0 or epoch == (opt.nEpochs + start_epoch):
            model_path = f"./weights/train/epoch_{epoch}.pth"
            
            if os.path.exists(model_path):
                # eval内部自带 tqdm 进度条，这里直接调用即可
                eval(model, testing_data_loader, model_path, opt.val_folder+output_folder, 
                     norm_size=norm_size, LOL=is_lol_v1, v2=is_lolv2_real, alpha=0.8)
                
                # 计算指标
                avg_psnr, avg_ssim, avg_lpips = metrics(im_dir, label_dir, use_GT_mean=False)
                
                psnr_list.append(avg_psnr)
                ssim_list.append(avg_ssim)
                lpips_list.append(avg_lpips)
                evaluated_epochs.append(epoch)
                
            torch.cuda.empty_cache()

    # ================= 第三阶段：生成最终排名报告并保存为 txt =================
    if len(psnr_list) > 0:
        # 自动计算各项指标的最强轮次 (PSNR和SSIM越大越好，LPIPS越小越好)
        best_psnr = max(psnr_list)
        best_psnr_epoch = evaluated_epochs[psnr_list.index(best_psnr)]
        
        best_ssim = max(ssim_list)
        best_ssim_epoch = evaluated_epochs[ssim_list.index(best_ssim)]
        
        best_lpips = min(lpips_list)
        best_lpips_epoch = evaluated_epochs[lpips_list.index(best_lpips)]

        # 拼接报告字符串，严格对齐你要求的格式
        report_str = f"\nBatch Evaluation Report for {opt.dataset}\n"
        report_str += "Weights Dir: ./weights/train\n"
        report_str += "{:<10} | {:<10} | {:<10} | {:<10}\n".format("Epoch", "PSNR", "SSIM", "LPIPS")
        report_str += "-" * 55 + "\n"
        
        for i in range(len(psnr_list)):
            report_str += "{:<10} | {:<10.4f} | {:<10.4f} | {:<10.4f}\n".format(
                evaluated_epochs[i], psnr_list[i], ssim_list[i], lpips_list[i])
            
        report_str += "\n" + "=" * 50 + "\n"
        report_str += "FINAL RANKING:\n"
        report_str += f"🏆 Best PSNR : Epoch {best_psnr_epoch} ({best_psnr:.4f} dB)\n"
        report_str += f"🏆 Best SSIM : Epoch {best_ssim_epoch} ({best_ssim:.4f})\n"
        report_str += f"🏆 Best LPIPS: Epoch {best_lpips_epoch} ({best_lpips:.4f})\n"
        report_str += "=" * 50 + "\n"

        # 1. 在终端打印出这份排版精美的报告
        print(report_str)

        # 2. 保存为 txt 文件
        now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if not os.path.exists("./weights/train/"):
            os.makedirs("./weights/train/")
            
        txt_path = f"./weights/train/metrics_{now}.txt"
        with open(txt_path, "w", encoding='utf-8') as f:
            f.write(report_str)
            
        print(f"\n========== 所有验证完毕，详细报告已保存至: {txt_path} ==========")


        