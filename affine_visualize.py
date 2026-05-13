import cv2
import os
import torch
import numpy as np
import copy
from ultralytics import YOLO
from pathlib import Path
import torch.nn.functional as F


# --------------------------
# 工具函数：创建目录+图片叠加
# --------------------------
def create_save_dirs(save_root: Path):
    dirs = {
        'original_merge': save_root / '01_original_rgb_ir_merge',
        'aligned_merge': save_root / '02_aligned_rgb_ir_merge',
        'rgb_comparison': save_root / '03_rgb_aligned_vs_original',
        'aligned_rgb_only': save_root / '04_aligned_rgb_only',
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def merge_two_images(img1, img2, alpha=0.5):
    if img1.shape[:2] != img2.shape[:2]:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), cv2.INTER_LINEAR)
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img1, alpha, img2, 1 - alpha, 0)


# --------------------------
# letterbox（复用你原版逻辑）
# --------------------------
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, stride=32):
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    channels = 3 if len(im.shape) > 2 else 1
    value = (114, 114, 114) if channels in [1, 3, 6] else (114, 114, 114, 114)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=value)
    return im, (top, bottom, left, right), r


# --------------------------
# 6通道预处理（返回RGB/IR原图+张量+元信息）
# --------------------------
def preprocess_official(img_path, params):
    orig_rgb = cv2.imread(img_path)
    orig_ir = cv2.imread(img_path.replace('visible', 'infrared'))
    if orig_rgb is None or orig_ir is None:
        raise FileNotFoundError(f"图片不存在：{img_path} 或 对应的红外图")

    im_visible = cv2.imread(img_path)
    im_infrared = cv2.imread(img_path.replace('visible', 'infrared'))

    h_vis, w_vis = im_visible.shape[:2]
    h_inf, w_inf = im_infrared.shape[:2]
    if h_vis != h_inf or w_vis != w_inf:
        r_vis = params['img_size'] / max(h_vis, w_vis)
        r_inf = params['img_size'] / max(h_inf, w_inf)
        im_visible = cv2.resize(im_visible, (int(w_vis * r_vis), int(h_vis * r_vis)), cv2.INTER_LINEAR)
        im_infrared = cv2.resize(im_infrared, (int(w_inf * r_inf), int(h_inf * r_inf)), cv2.INTER_LINEAR)

    b, g, r = cv2.split(im_visible)
    b2, g2, r2 = cv2.split(im_infrared)
    im = cv2.merge((b, g, r, b2, g2, r2))  # (H,W,6)

    im, pad_info, scale = letterbox(im, new_shape=(params['img_size'], params['img_size']))
    img = im.transpose(2, 0, 1)  # (6,H,W)

    # 与你原来一致：每3通道倒序一次
    img3c = np.ascontiguousarray(img[:3, :, :][::-1])
    img3c2 = np.ascontiguousarray(img[3:, :, :][::-1])
    img = np.concatenate((img3c, img3c2), axis=0)  # (6,H,W)

    img = np.float32(img) / 255.0
    tensor = torch.from_numpy(img).unsqueeze(0).to(params['device'])

    print(f"✅ 预处理完成：tensor={tuple(tensor.shape)} | pad_info={pad_info} | scale={scale}")
    return tensor, orig_rgb, orig_ir, pad_info, scale

# ==================== 修改点 ①：新增 2x3 affine 的求逆函数 ====================
def invert_theta_2x3(theta_2x3: torch.Tensor) -> torch.Tensor:
    """
    theta_2x3: (1,2,3) or (B,2,3)
    return:    same shape, inverse transform
    """
    B = theta_2x3.shape[0]
    device = theta_2x3.device
    dtype = theta_2x3.dtype

    T = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(B, 1, 1)
    T[:, :2, :] = theta_2x3
    T_inv = torch.inverse(T)
    return T_inv[:, :2, :]
# ========================================================================


# --------------------------
# Hook 提取 affine_params（第13层）
# --------------------------
def extract_affine_params_from_layer(model, tensor, layer_idx=13):
    """
    你的架构中：13层 = SilenceList index=2，输出 affine_params: (B,6)
    """
    activation = {}

    def save_activation(module, inp, out):
        activation['output'] = out.detach()

    target_layer = model.model[layer_idx]
    hook = target_layer.register_forward_hook(save_activation)

    model.eval()
    with torch.no_grad():
        _ = model(tensor)
    hook.remove()

    affine = activation['output']
    # print(affine)
    if not torch.is_tensor(affine):
        raise TypeError(f"Hook output is not Tensor, got {type(affine)}")
    if affine.ndim != 2 or affine.size(1) != 6:
        raise ValueError(f"Expected affine_params shape (B,6), got {tuple(affine.shape)}")

    affine_np = affine.float().cpu().numpy()[0]  # [6]
    print(f"✅ affine_params提取完成：{affine_np}")
    return affine_np


# --------------------------
# affine_params 作用于原图（和模型 forward 同语义：dst->src）
# --------------------------
def align_image_with_affine_params_torch(orig_rgb, affine_params, padding_mode='border', use_inverse=False):
    """
    精简版：去掉pad相关逻辑，仅保留核心仿射变换，和训练时形变效果一致
    affine_params: [a,b,c,d,tx,ty]，与训练时affine_grid(theta)语义完全一致
    """
    print(orig_rgb.shape)
    print(affine_params)
    # 1) 直接使用原图尺寸（无pad/裁剪，和训练时rgb_feat尺寸对齐）
    H, W = orig_rgb.shape[:2]

    # 2) numpy -> torch (1,3,H,W) in [0,1]（和训练时张量格式一致）
    x = torch.from_numpy(orig_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0  # (1,3,H,W)

    # 3) 构造theta（和训练时完全相同的逻辑）
    a,b,c,d,tx,ty = [float(v) for v in affine_params]
    theta = torch.tensor([[[a, b, tx],
                           [c, d, ty]]], dtype=torch.float32)  # (1,2,3)

    if use_inverse:
        theta = invert_theta_2x3(theta)

    # 4) 核心仿射变换（复现训练时的warp逻辑）
    grid = F.affine_grid(theta, size=x.size(), align_corners=False)  # (1,H,W,2)
    y = F.grid_sample(x, grid, mode='bilinear', padding_mode=padding_mode, align_corners=False)

    # 5) torch -> numpy uint8（直接输出，无额外裁剪/resize）
    y_np = (y[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    
    return y_np

def save_all_comparison_images(orig_rgb, orig_ir, aligned_rgb, aligned_ir, img_path, save_dirs, weight_path):
    img_name = Path(img_path).stem
    model_dir = os.path.dirname(os.path.dirname(weight_path))
    model_name = os.path.basename(model_dir)

    orig_merge = merge_two_images(orig_rgb, orig_ir, alpha=0.5)
    cv2.imwrite(str(save_dirs['original_merge'] / f"{model_name}_{img_name}_orig_rgb_ir_merge.jpg"), orig_merge)

    aligned_merge = merge_two_images(aligned_rgb, aligned_ir, alpha=0.5)
    cv2.imwrite(str(save_dirs['aligned_merge'] / f"{model_name}_{img_name}_aligned_rgb_ir_merge.jpg"), aligned_merge)

    rgb_comp = merge_two_images(aligned_rgb, orig_rgb, alpha=0.6)
    cv2.imwrite(str(save_dirs['rgb_comparison'] / f"{model_name}_{img_name}_aligned_vs_orig_rgb.jpg"), rgb_comp)

    cv2.imwrite(str(save_dirs['aligned_rgb_only'] / f"{model_name}_{img_name}_aligned_rgb.jpg"), aligned_rgb)
    print(f"✅ 保存完成：{save_dirs['aligned_rgb_only']}")


# --------------------------
# 配置参数
# --------------------------
params = {
    'weight': '/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/300epoch-align-1supervise-multiscale10505_01005005/weights/best.pt',
    'device': 'cuda:0',
    'layer_affine': 23,      # 你确认的 affine 参数层
    'img_size': 320,
    'save_dir': 'aligned_visualization_affine',
    # 若整体方向反了，把这个改 True
    'use_inverse_affine': False,
}


if __name__ == "__main__":
    save_root = Path(params['save_dir'])
    save_dirs = create_save_dirs(save_root)

    model_yolo = YOLO(params['weight'])
    model = copy.deepcopy(model_yolo.model).to(params['device'])
    model.eval()
    print(f"✅ 模型加载完成：总层数={len(model.model)}")

    # img_path = "/media/data5/zhangquan/clg/Anti-UAV-320-40/visible/test/20190925_124000_1_4_visibleI0013.jpg"
    img_path = "/media/data5/zhangquan/clg/Anti-UAV-320-40/visible/test/20190925_111757_1_1_visibleI0001.jpg"

    input_tensor, orig_rgb, orig_ir, pad_info, scale = preprocess_official(img_path, params)

    # 1) 提取 affine_params（第13层）
    affine_params = extract_affine_params_from_layer(model, input_tensor, params['layer_affine'])

    # 2) 用 affine_params 对齐原图 RGB
    print("🔄 开始对齐原图RGB（使用 affine_params）...")
    aligned_rgb = align_image_with_affine_params_torch(
        orig_rgb,
        affine_params,
        use_inverse=params['use_inverse_affine']   
    )

    # H, W = 320, 320
    # tx_test = 0.0
    # ty_test = 20 / (H / 2)  # = 20 / 160 = 0.125
    # test_params = [1, 0, 0, 1, tx_test, ty_test]

    # aligned_rgb = align_image_with_affine_params_torch(orig_rgb, test_params,use_inverse=params['use_inverse_affine'])
    # cv2.imwrite("test_down_20px.jpg", aligned_rgb)


    # 3) 保存对比图
    print("💾 开始保存4类图...")
    save_all_comparison_images(orig_rgb, orig_ir, aligned_rgb, orig_ir, img_path, save_dirs, params['weight'])

    print("\n🎉 完成！输出目录：", save_root)
