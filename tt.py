import os
# 屏蔽干扰信息
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
import glob
import cv2
import lpips
import numpy as np
import argparse
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader

# 引入项目模块
from net.CIDNet import CIDNet
from data.data import get_eval_set # 只需要引入这个即可
from datetime import datetime
# -------------------------------------------------------------------
# 1. 鲁棒的指标计算函数
# -------------------------------------------------------------------
def ssim(prediction, target):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = prediction.astype(np.float64)
    img2 = target.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5] 
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def calculate_ssim(target, ref):
    img1 = np.array(target, dtype=np.float64)
    img2 = np.array(ref, dtype=np.float64)
    if not img1.shape == img2.shape:
        return 0 
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    return 0

def calculate_psnr(target, ref):
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(ref, dtype=np.float32)
    diff = img1 - img2
    mse = np.mean(np.square(diff))
    if mse == 0:
        return 100.0
    psnr = 10.0 * np.log10(255.0 * 255.0 / (mse + 1e-8))
    return psnr

def run_metrics(im_dir, label_dir, lpips_fn):
    avg_psnr, avg_ssim, avg_lpips = 0, 0, 0
    n = 0
    
    file_list = sorted(glob.glob(im_dir))
    if len(file_list) == 0:
        return 0, 0, 0

    for item in file_list:
        name = os.path.basename(item)
        gt_path = os.path.join(label_dir, name)
        
        # GT 路径容错 (防止 .png vs .jpg 不匹配)
        if not os.path.exists(gt_path):
            base_name = os.path.splitext(name)[0]
            for ext in ['.png', '.jpg', '.JPG', '.bmp']:
                if os.path.exists(os.path.join(label_dir, base_name + ext)):
                    gt_path = os.path.join(label_dir, base_name + ext)
                    break
            if not os.path.exists(gt_path):
                continue 

        try:
            im1 = Image.open(item).convert('RGB')
            im2 = Image.open(gt_path).convert('RGB')
            
            # 强制对齐尺寸 (以 GT 为准)
            (w, h) = im2.size
            if im1.size != im2.size:
                im1 = im1.resize((w, h), Image.BICUBIC)
            
            im1_np = np.array(im1)
            im2_np = np.array(im2)

            avg_psnr += calculate_psnr(im1_np, im2_np)
            avg_ssim += calculate_ssim(im1_np, im2_np)

            # LPIPS
            t1 = lpips.im2tensor(im1_np).cuda()
            t2 = lpips.im2tensor(im2_np).cuda()
            avg_lpips += lpips_fn.forward(t2, t1).item()
            n += 1
        except Exception as e:
            print(f"\n[Error] Processing {name}: {e}")
            continue

    if n == 0: return 0, 0, 0
    return avg_psnr / n, avg_ssim / n, avg_lpips / n

# -------------------------------------------------------------------
# 2. 推理函数 (Inference)
# -------------------------------------------------------------------
def inference(model, loader, output_folder, gamma_val=1.0):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        
    model.eval()
    with torch.no_grad():
        for batch in loader:
            # 适配不同的 Dataset 返回格式
            if len(batch) == 2:
                input_img, name = batch[0], batch[1]
            elif len(batch) >= 3:
                input_img = batch[0]
                name = batch[1] if isinstance(batch[1], (list, tuple)) else batch[2]
                # 某些 dataset 返回 (input, gt, name) 或者 (input, name, h, w)
            else:
                continue

            input_img = input_img.cuda()
            output = model(input_img ** gamma_val) # Gamma 矫正
            output = torch.clamp(output, 0, 1)
            
            output_img = transforms.ToPILImage()(output.squeeze(0))
            output_img.save(os.path.join(output_folder, name[0]))

# -------------------------------------------------------------------
# 3. 主程序
# -------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='lol_v1', help='lol_v1, lolv2_real, etc.')
    parser.add_argument('--weights_dir', type=str, default='./weights/train', help='Folder containing epoch_*.pth') #训练权重路径  #########
    parser.add_argument('--val_out_dir', type=str, default='./results/temp_batch_test/lolv1-18', help='Temp folder for generated images')
    args = parser.parse_args()

    # 1. 准备数据加载器
    print(f"===> Loading Dataset: {args.dataset}")
    
    # 路径配置 (请确保这里的路径是你本地真实的路径)
    if args.dataset == 'lol_v1':
        test_set = get_eval_set('./datasets/LOLdataset/eval15/low')
        label_dir = './datasets/LOLdataset/eval15/high/'
    elif args.dataset == 'lolv2_real':
        test_set = get_eval_set('./datasets/LOLv2/Real_captured/Test/Low')
        label_dir = './datasets/LOLv2/Real_captured/Test/Normal/'
    elif args.dataset == 'lolv2_syn':
        test_set = get_eval_set('./datasets/LOLv2/Synthetic/Test/Low')
        label_dir = './datasets/LOLv2/Synthetic/Test/Normal/'
    else:
        print(f"Error: Dataset {args.dataset} path not defined in script.")
        exit()

    test_loader = DataLoader(dataset=test_set, num_workers=4, batch_size=1, shuffle=False)

    # 2. 初始化模型和 LPIPS
    print("===> Building Model & LPIPS...")
    model = CIDNet().cuda()
    lpips_fn = lpips.LPIPS(net='alex').cuda()

    # 3. 查找并排序权重文件
    # 假设文件名格式为 "epoch_100.pth"
    pth_files = glob.glob(os.path.join(args.weights_dir, "epoch_*.pth"))
    
    # 关键优化：按数字大小排序，而不是字符串顺序 (5, 10, 100 而不是 10, 100, 5)
    try:
        pth_files.sort(key=lambda x: int(os.path.basename(x).split('_')[1].split('.')[0]))
    except:
        print("Warning: Filename format is not 'epoch_X.pth', sorting by name instead.")
        pth_files.sort()

    if len(pth_files) == 0:
        print(f"No .pth files found in {args.weights_dir}")
        exit()

    print(f"===> Found {len(pth_files)} checkpoints. Starting batch evaluation...")
    
    # 记录最佳结果
    best_psnr = {"epoch": 0, "val": 0.0}
    best_ssim = {"epoch": 0, "val": 0.0}
    best_lpips = {"epoch": 0, "val": 99.9}
    
    # 2. 保存为 txt 文件
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")          
    log_path = f"./weights/train/A_metrics_{now}.txt"
    with open(log_path, "w", encoding='utf-8') as f:

        f.write(f"Batch Evaluation Report for {args.dataset}\n")
        f.write(f"Weights Dir: {args.weights_dir}\n")
        f.write(f"{'Epoch':<10} | {'PSNR':<10} | {'SSIM':<10} | {'LPIPS':<10}\n")
        f.write("-" * 55 + "\n")

    # 4. 循环评估
    for pth in tqdm(pth_files, desc="Evaluating Checkpoints"):
        try:
            epoch_num = int(os.path.basename(pth).split('_')[1].split('.')[0])
        except:
            epoch_num = "Unknown"
        
        # 加载权重
        try:
            model.load_state_dict(torch.load(pth))
        except Exception as e:
            print(f"Fail to load {pth}, skip. Error: {e}")
            continue
            
        # 推理 (生成的图片会覆盖之前的图片，节省空间)
        inference(model, test_loader, args.val_out_dir)
        
        # 计算指标
        cur_psnr, cur_ssim, cur_lpips = run_metrics(
            os.path.join(args.val_out_dir, "*.png"), 
            label_dir, 
            lpips_fn
        )
        
        # 更新最佳 (LPIPS 越小越好)
        if cur_psnr > best_psnr["val"]: best_psnr = {"epoch": epoch_num, "val": cur_psnr}
        if cur_ssim > best_ssim["val"]: best_ssim = {"epoch": epoch_num, "val": cur_ssim}
        if cur_lpips < best_lpips["val"]: best_lpips = {"epoch": epoch_num, "val": cur_lpips}
            
        # 实时打印
        tqdm.write(f"Epoch {epoch_num}: PSNR={cur_psnr:.4f}, SSIM={cur_ssim:.4f}, LPIPS={cur_lpips:.4f}")
        
        # 写入文件
        with open(log_path, "a") as f:
            f.write(f"{epoch_num:<10} | {cur_psnr:<10.4f} | {cur_ssim:<10.4f} | {cur_lpips:<10.4f}\n")

    # 5. 输出最终结论
    final_msg = (
        "\n" + "="*50 + "\n"
        "FINAL RANKING:\n"
        f"🏆 Best PSNR : Epoch {best_psnr['epoch']} ({best_psnr['val']:.4f} dB)\n"
        f"🏆 Best SSIM : Epoch {best_ssim['epoch']} ({best_ssim['val']:.4f})\n"
        f"🏆 Best LPIPS: Epoch {best_lpips['epoch']} ({best_lpips['val']:.4f})\n"
        + "="*50
    )
    
    # with open(log_path, "a") as f:
    #     f.write(final_msg)

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n" + "👇"*26 + "\n")
        f.write(final_msg)
        f.flush()  # 确保写入缓冲区
        os.fsync(f.fileno())  # 确保 OS 写入磁盘

    print(final_msg)

    print(f"Full report saved to: {log_path}")