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
    """创建保存子目录（4类：3类对比 + 单独aligned_rgb）"""
    dirs = {
        'original_merge': save_root / '01_original_rgb_ir_merge',   # 原始RGB+IR叠加
        'aligned_merge': save_root / '02_aligned_rgb_ir_merge',     # 调整后RGB+IR叠加
        'rgb_comparison': save_root / '03_rgb_aligned_vs_original', # 调整后RGB vs 调整前RGB叠加
        # ================== 新增：单独保存对齐后RGB ==================
        'aligned_rgb_only': save_root / '04_aligned_rgb_only',      # 调整后RGB单独图
        # ============================================================
    }
    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)
    return dirs


def merge_two_images(img1, img2, alpha=0.5):
    """
    叠加两张图片（等尺寸）
    :param img1: 第一张图（如RGB）
    :param img2: 第二张图（如IR/调整后RGB）
    :param alpha: 第一张图透明度（0~1），第二张图透明度=1-alpha
    """
    # 统一尺寸
    if img1.shape[:2] != img2.shape[:2]:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), cv2.INTER_LINEAR)
    # 单通道转3通道（如IR是单通道）
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    # 叠加
    merged = cv2.addWeighted(img1, alpha, img2, 1 - alpha, 0)
    return merged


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
    # 1. 读取原始RGB和IR（用于最终可视化对比）
    orig_rgb = cv2.imread(img_path)
    orig_ir = cv2.imread(img_path.replace('visible', 'infrared'))
    if orig_rgb is None or orig_ir is None:
        raise FileNotFoundError(f"图片不存在：{img_path} 或 对应的红外图")

    # 2. 读取用于拼接6通道的输入（这里沿用你的写法：都是3通道读入）
    im_visible = cv2.imread(img_path)
    im_infrared = cv2.imread(img_path.replace('visible', 'infrared'))

    # 3. 若两模态尺寸不一致，做一次粗对齐缩放（沿用你的逻辑）
    h_vis, w_vis = im_visible.shape[:2]
    h_inf, w_inf = im_infrared.shape[:2]
    if h_vis != h_inf or w_vis != w_inf:
        r_vis = params['img_size'] / max(h_vis, w_vis)
        r_inf = params['img_size'] / max(h_inf, w_inf)
        im_visible = cv2.resize(im_visible, (int(w_vis * r_vis), int(h_vis * r_vis)), cv2.INTER_LINEAR)
        im_infrared = cv2.resize(im_infrared, (int(w_inf * r_inf), int(h_inf * r_inf)), cv2.INTER_LINEAR)

    # 4. 拼接6通道
    b, g, r = cv2.split(im_visible)
    b2, g2, r2 = cv2.split(im_infrared)
    im = cv2.merge((b, g, r, b2, g2, r2))  # (H,W,6)

    # 5. letterbox到网络输入尺寸
    im, pad_info, scale = letterbox(im, new_shape=(params['img_size'], params['img_size']))
    top, bottom, left, right = pad_info

    # 6. 转模型输入张量：CHW + 归一化
    img = im.transpose(2, 0, 1)  # (6,H,W)

    # 你原来这里做了[::-1]，我保持一致（但注意这是把通道顺序倒过来）
    img3c = np.ascontiguousarray(img[:3, :, :][::-1])
    img3c2 = np.ascontiguousarray(img[3:, :, :][::-1])
    img = np.concatenate((img3c, img3c2), axis=0)  # (6,H,W)

    img = np.float32(img) / 255.0
    tensor = torch.from_numpy(img).unsqueeze(0).to(params['device'])

    print(f"✅ 预处理完成：tensor={tuple(tensor.shape)} | pad_info={pad_info} | scale={scale}")
    return tensor, orig_rgb, orig_ir, pad_info, scale


# --------------------------
# 提取 delta_grid 并上采样到输入尺寸
# --------------------------
def extract_and_resize_delta_grid(model, tensor, layer_idx, target_hw):
    """
    假设你已经在 DCMA 中 return 了：
        delta_grid = offset.permute(0,2,3,1) * self.offset_scale
    所以此处 hook 到的是 delta_grid: (B,h,w,2)
    """
    activation = {}

    def save_activation(module, inp, out):
        if not torch.is_tensor(out):
            raise TypeError(f"Hook output is not Tensor, got {type(out)}")
        activation['output'] = out.detach()

    target_layer = model.model[layer_idx]
    hook = target_layer.register_forward_hook(save_activation)

    model.eval()
    with torch.no_grad():
        _ = model(tensor)
    hook.remove()

    delta = activation['output']  # (B,h,w,2)
    if delta.ndim != 4 or delta.size(-1) != 2:
        raise ValueError(f"Expected delta_grid shape (B,h,w,2), got {tuple(delta.shape)}")

    # ================== 修改点 1 ==================
    # 原因：F.interpolate 需要 NCHW，而 delta_grid 是 NHW2
    # 作用：先转 NCHW 上采样，再转回 NHW2
    delta_nchw = delta.permute(0, 3, 1, 2).contiguous()  # (B,2,h,w)
    delta_up = F.interpolate(delta_nchw, size=target_hw, mode='bilinear', align_corners=False)  # (B,2,H,W)
    delta_up = delta_up.permute(0, 2, 3, 1).contiguous()  # (B,H,W,2)
    # ============================================

    print(f"✅ delta_grid提取完成：原始={tuple(delta.shape)} → 上采样={tuple(delta_up.shape)}")
    return delta_up[0].cpu().numpy()  # (H,W,2)


# --------------------------
# 用 delta_grid 对原图做 warp（与模型内部 grid_sample 的量纲一致）
# --------------------------
def align_image_with_delta_grid(img, delta_grid_hw2, pad_info, img_size):
    """
    img: 原始RGB图 (H0,W0,3)
    delta_grid_hw2: (H,W,2)，归一化坐标位移（已包含 offset_scale）
    pad_info: letterbox padding (top,bottom,left,right)
    """
    top, bottom, left, right = pad_info

    # 1) 先把原图缩放到 letterbox 的有效区域，再补padding到 img_size
    resized_img = cv2.resize(img, (img_size - left - right, img_size - top - bottom), cv2.INTER_LINEAR)
    padded_img = cv2.copyMakeBorder(
        resized_img, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    H, W = padded_img.shape[:2]
    if (delta_grid_hw2.shape[0] != H) or (delta_grid_hw2.shape[1] != W):
        raise ValueError(f"delta_grid size {delta_grid_hw2.shape[:2]} != padded_img size {(H, W)}")

    # ================== 修改点 2 ==================
    # 原因：remap 需要像素坐标网格；meshgrid 要保证 x对应W, y对应H
    # 作用：构造正确的基准网格
    x_base, y_base = np.meshgrid(np.arange(W), np.arange(H))  # shape(H,W)
    x_base = x_base.astype(np.float32)
    y_base = y_base.astype(np.float32)
    # ============================================

    # ================== 修改点 3 ==================
    # 原因：delta_grid 是“归一化坐标位移”，必须换算到像素位移才能 remap
    # 作用：dx_pix = dx_norm * (W-1)/2；dy_pix = dy_norm * (H-1)/2
    dx_norm = delta_grid_hw2[:, :, 0].astype(np.float32)
    dy_norm = delta_grid_hw2[:, :, 1].astype(np.float32)
    dx_pix = dx_norm * (W - 1) / 2.0
    dy_pix = dy_norm * (H - 1) / 2.0
    # ============================================

    # remap 的语义：输出像素去输入的哪个位置采样
    map_x = x_base + dx_pix
    map_y = y_base + dy_pix

    # 越界裁剪
    map_x = np.clip(map_x, 0, W - 1).astype(np.float32)
    map_y = np.clip(map_y, 0, H - 1).astype(np.float32)

    aligned_padded = cv2.remap(
        padded_img,
        map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114)
    )

    # 2) 去 padding 并还原到原图尺寸
    aligned_crop = aligned_padded[top:H - bottom, left:W - right]
    aligned_img = cv2.resize(aligned_crop, (img.shape[1], img.shape[0]), cv2.INTER_LINEAR)
    return aligned_img


# --------------------------
# 保存4类图（新增单独aligned_rgb）
# --------------------------
def save_all_comparison_images(orig_rgb, orig_ir, aligned_rgb, aligned_ir, img_path, save_dirs, weight_path):
    img_name = Path(img_path).stem
    model_dir = os.path.dirname(os.path.dirname(weight_path))
    model_name = os.path.basename(model_dir)

    # 1) 原始 RGB+IR
    orig_merge = merge_two_images(orig_rgb, orig_ir, alpha=0.5)
    orig_merge_path = save_dirs['original_merge'] / f"{model_name}_{img_name}_orig_rgb_ir_merge.jpg"
    cv2.imwrite(str(orig_merge_path), orig_merge)
    print(f"✅ 原始叠加图：{orig_merge_path}")

    # 2) 对齐后 RGB+IR
    aligned_merge = merge_two_images(aligned_rgb, aligned_ir, alpha=0.5)
    aligned_merge_path = save_dirs['aligned_merge'] / f"{model_name}_{img_name}_aligned_rgb_ir_merge.jpg"
    cv2.imwrite(str(aligned_merge_path), aligned_merge)
    print(f"✅ 对齐后叠加图：{aligned_merge_path}")

    # 3) 对齐后RGB vs 原始RGB
    rgb_comparison = merge_two_images(aligned_rgb, orig_rgb, alpha=0.6)
    rgb_compare_path = save_dirs['rgb_comparison'] / f"{model_name}_{img_name}_aligned_vs_orig_rgb.jpg"
    cv2.imwrite(str(rgb_compare_path), rgb_comparison)
    print(f"✅ RGB对比图：{rgb_compare_path}")

    # ================== 新增：单独保存对齐后RGB ==================
    aligned_rgb_path = save_dirs['aligned_rgb_only'] / f"{model_name}_{img_name}_aligned_rgb.jpg"
    cv2.imwrite(str(aligned_rgb_path), aligned_rgb)
    print(f"✅ 对齐后RGB单图：{aligned_rgb_path}")
    # ============================================================


# --------------------------
# 配置参数
# --------------------------
params = {
    'weight': '/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/300epoch-align-1supervise-multiscale4/weights/best.pt',
    'device': 'cuda:0',
    'layer': 22,      # 你现在第13层应返回 delta_grid（SilenceList index=2）
    'img_size': 320,
    'save_dir': 'aligned_visualization_delta_grid',
}


# --------------------------
# 主流程
# --------------------------
if __name__ == "__main__":
    save_root = Path(params['save_dir'])
    save_dirs = create_save_dirs(save_root)

    # 加载模型
    model_yolo = YOLO(params['weight'])
    model = copy.deepcopy(model_yolo.model).to(params['device'])
    model.eval()
    print(f"✅ 模型加载完成：总层数={len(model.model)}")

    # 测试图片路径
    img_path = "/media/data5/zhangquan/clg/Anti-UAV-320-40/visible/test/20190925_124000_1_4_visibleI0013.jpg"

    # 预处理
    input_tensor, orig_rgb, orig_ir, pad_info, scale = preprocess_official(img_path, params)

    # 提取 delta_grid 并上采样到输入尺寸 (H,W)=(img_size,img_size)
    target_hw = (params['img_size'], params['img_size'])
    delta_grid_hw2 = extract_and_resize_delta_grid(model, input_tensor, params['layer'], target_hw)

    # 对齐原图 RGB（IR 不动，仅用于叠加对比）
    print("🔄 开始对齐原图RGB（使用 delta_grid）...")
    aligned_rgb = align_image_with_delta_grid(orig_rgb, delta_grid_hw2, pad_info, img_size=params['img_size'])

    # 保存结果
    print("💾 开始保存4类图...")
    save_all_comparison_images(orig_rgb, orig_ir, aligned_rgb, orig_ir, img_path, save_dirs, params['weight'])

    print("\n🎉 完成！输出目录：", save_root)

    # 方向若反（整体偏移相反），只需要在 align_image_with_delta_grid() 里把：
    #   map_x = x_base + dx_pix; map_y = y_base + dy_pix
    # 改为：
    #   map_x = x_base - dx_pix; map_y = y_base - dy_pix
