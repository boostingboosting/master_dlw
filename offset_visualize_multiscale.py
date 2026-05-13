import os
import cv2
import copy
import torch
import numpy as np
from pathlib import Path
import torch.nn.functional as F
from ultralytics import YOLO


# ============================================================
# 目录创建 + 图像叠加
# ============================================================
def create_save_dirs(save_root: Path):
    dirs = {
        "original_merge": save_root / "01_original_rgb_ir_merge",
        "aligned_merge": save_root / "02_aligned_rgb_ir_merge",
        "rgb_comparison": save_root / "03_rgb_aligned_vs_original",
        "aligned_rgb_only": save_root / "04_aligned_rgb_only",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def merge_two_images(img1, img2, alpha=0.5):
    if img1.shape[:2] != img2.shape[:2]:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), cv2.INTER_LINEAR)
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img1, alpha, img2, 1 - alpha, 0)


def save_all_comparison_images(orig_rgb, orig_ir, aligned_rgb, img_path, save_dirs, weight_path,use_level):
    img_name = Path(img_path).stem
    model_dir = os.path.dirname(os.path.dirname(weight_path))
    model_name = os.path.basename(model_dir)

    orig_merge = merge_two_images(orig_rgb, orig_ir, alpha=0.5)
    cv2.imwrite(str(save_dirs["original_merge"] / f"{model_name}+{img_name}_{use_level}.jpg"), orig_merge)

    aligned_merge = merge_two_images(aligned_rgb, orig_ir, alpha=0.5)
    cv2.imwrite(str(save_dirs["aligned_merge"] / f"{model_name}+{img_name}_{use_level}.jpg"), aligned_merge)

    rgb_cmp = merge_two_images(aligned_rgb, orig_rgb, alpha=0.6)
    cv2.imwrite(str(save_dirs["rgb_comparison"] / f"{model_name}+{img_name}_{use_level}.jpg"), rgb_cmp)

    cv2.imwrite(str(save_dirs["aligned_rgb_only"] / f"{model_name}+{img_name}_{use_level}.jpg"), aligned_rgb)

    print("✅ 保存完成：", save_dirs["original_merge"])


# ============================================================
# letterbox：可视化强制 auto=False，保证输出严格 img_size×img_size
# ============================================================
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=False, stride=32):
    """
    # ===================== # ==== MOD ==== =====================
    # 原因：auto=True 会 mod stride，导致输出可能不是严格 new_shape
    # 作用：可视化时强制输出严格为 img_size×img_size，grid 才能正确上采样/应用
    # ===========================================================
    """
    shape = im.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, (top, bottom, left, right), r


# ============================================================
# 6通道预处理：同时返回 orig_rgb/orig_ir 以及模型输入 tensor 和 pad_info
# ============================================================
def preprocess_6ch(img_path, img_size=320, device="cuda:0"):
    orig_rgb = cv2.imread(img_path)
    orig_ir = cv2.imread(img_path.replace("visible", "infrared"))
    if orig_rgb is None or orig_ir is None:
        raise FileNotFoundError(f"图片不存在：{img_path} 或对应红外图不存在")

    im_vis = orig_rgb.copy()
    im_ir = orig_ir.copy()

    # 先确保两模态粗对齐到同尺度（你原逻辑）
    h_vis, w_vis = im_vis.shape[:2]
    h_ir, w_ir = im_ir.shape[:2]
    if (h_vis != h_ir) or (w_vis != w_ir):
        r_vis = img_size / max(h_vis, w_vis)
        r_ir = img_size / max(h_ir, w_ir)
        im_vis = cv2.resize(im_vis, (int(w_vis * r_vis), int(h_vis * r_vis)), cv2.INTER_LINEAR)
        im_ir = cv2.resize(im_ir, (int(w_ir * r_ir), int(h_ir * r_ir)), cv2.INTER_LINEAR)

    # 拼 6 通道（BGR + BGR）
    b, g, r = cv2.split(im_vis)
    b2, g2, r2 = cv2.split(im_ir)
    im6 = cv2.merge((b, g, r, b2, g2, r2))  # (H,W,6)

    # letterbox 到 img_size×img_size（auto=False）
    im6, pad_info, scale = letterbox(im6, new_shape=(img_size, img_size), auto=False)

    # CHW + 归一化
    chw = im6.transpose(2, 0, 1)  # (6,H,W)

    # 你原来做了 [::-1]，这里保持一致：BGR->RGB
    vis3 = np.ascontiguousarray(chw[:3][::-1])   # RGB
    ir3  = np.ascontiguousarray(chw[3:][::-1])   # RGB(来自IR的BGR反转)
    chw6 = np.concatenate((vis3, ir3), axis=0).astype(np.float32) / 255.0  # (6,H,W)

    tensor = torch.from_numpy(chw6).unsqueeze(0).to(device)
    print(f"✅ preprocess: input tensor = {tuple(tensor.shape)}, pad_info={pad_info}, scale={scale}")
    return tensor, orig_rgb, orig_ir, pad_info


# ============================================================
# 从模型输出里自动找 grid40/grid20/grid10
# ============================================================
def _flatten_any(obj):
    """把嵌套的 tuple/list/dict 展开为一个 list（只拿 Tensor）。"""
    out = []
    if torch.is_tensor(obj):
        return [obj]
    if isinstance(obj, dict):
        for v in obj.values():
            out += _flatten_any(v)
        return out
    if isinstance(obj, (list, tuple)):
        for x in obj:
            out += _flatten_any(x)
        return out
    return out


def extract_multiscale_grids(model, input_tensor, levels=(40, 20, 10)):
    """
    # ===================== # ==== MOD ==== =====================
    # 原因：Ultralytics/自定义 forward 输出结构经常变化，不要写死 out[3] 等索引
    # 作用：自动扫描输出中的 Tensor，找到 shape=(B,h,w,2) 且 h in levels 的 grid
    # ===========================================================
    """
    model.eval()
    with torch.no_grad():
        out = model(input_tensor)

    tensors = _flatten_any(out)
    grids = {}
    for t in tensors:
        if (t.ndim == 4) and (t.size(-1) == 2):
            h, w = int(t.shape[1]), int(t.shape[2])
            if (h in levels) and (w in levels):
                # 取第一个出现的
                if h not in grids:
                    grids[h] = t

    # 检查是否都找到了
    missing = [hw for hw in levels if hw not in grids]
    if len(missing) > 0:
        # 打印一下所有候选，方便你排查
        cand = [(tuple(t.shape), str(t.dtype), str(t.device)) for t in tensors if (torch.is_tensor(t) and t.ndim == 4)]
        raise RuntimeError(
            f"没有从模型输出中找到这些 grid: {missing}。"
            f"请确认 MultiScaleCascadeAligner 是否真的 return 了 grid。候选 4D tensor: {cand[:20]}"
        )

    # 返回按高->低顺序
    return [grids[levels[0]], grids[levels[1]], grids[levels[2]]]


# ============================================================
# grid 上采样到 img_size（320×320）
# ============================================================
def upsample_grid_to_img(grid_bhw2, target_hw=(320, 320)):
    """
    grid_bhw2: [B,h,w,2] (out->in), normalized coords in [-1,1]
    """
    g = grid_bhw2.permute(0, 3, 1, 2).contiguous()  # [B,2,h,w]
    g_up = F.interpolate(g, size=target_hw, mode="bilinear", align_corners=False)
    return g_up.permute(0, 2, 3, 1).contiguous()    # [B,H,W,2]


# ============================================================
# 用最终 grid(out->in) warp 原图（严格复现 grid_sample 语义）
# ============================================================
def warp_original_with_grid(orig_bgr, grid_hw2, pad_info, img_size=320, align_corners=False, device="cuda:0"):
    """
    orig_bgr: 原图 BGR(H0,W0,3)
    grid_hw2: torch.Tensor [H,W,2] out->in，归一化坐标
    pad_info: (top,bottom,left,right)
    return: aligned_bgr (H0,W0,3)
    """
    top, bottom, left, right = pad_info

    # 1) 原图 -> padded(320×320)，必须与 preprocess 的 pad_info 一致
    resized = cv2.resize(orig_bgr, (img_size - left - right, img_size - top - bottom), cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )  # (320,320,3)

    # 2) padded -> torch (1,3,H,W)，这里只影响颜色：BGR->RGB（几何无关）
    img_rgb = padded[:, :, ::-1].copy()
    img_t = torch.from_numpy(img_rgb).to(device).float() / 255.0
    img_t = img_t.permute(2, 0, 1).unsqueeze(0).contiguous()  # [1,3,320,320]

    # 3) grid -> torch (1,H,W,2)
    if grid_hw2.ndim == 3:
        grid_t = grid_hw2.unsqueeze(0)
    else:
        grid_t = grid_hw2
    grid_t = grid_t.to(device).float()  # 用 float32 稳

    # 4) grid_sample：输出 aligned padded
    aligned_t = F.grid_sample(
        img_t, grid_t,
        mode="bilinear",
        padding_mode="border",
        align_corners=align_corners
    )  # [1,3,320,320]

    # 5) torch -> cv2
    aligned_rgb = (aligned_t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    aligned_bgr = aligned_rgb[:, :, ::-1]  # RGB->BGR

    # 6) 去 padding + resize 回原图尺寸
    H, W = aligned_bgr.shape[:2]
    aligned_crop = aligned_bgr[top:H - bottom, left:W - right]
    aligned_back = cv2.resize(aligned_crop, (orig_bgr.shape[1], orig_bgr.shape[0]), cv2.INTER_LINEAR)
    return aligned_back


# ============================================================
# 主流程
# ============================================================
if __name__ == "__main__":
    params = {
        "weight": "/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/multiScale-affine111-64batch/weights/best.pt",
        "device": "cuda:0",
        "img_size": 320,
        "save_dir": "aligned_visualization_multiscale_grid",
        "img_path": "/media/data5/zhangquan/clg/Anti-UAV-320-40/visible/test/20190925_124000_1_4_visibleI0013.jpg",
        # "img_path": "/media/data5/zhangquan/clg/Anti-UAV-320-40/visible/test/20190925_111757_1_1_visibleI0001.jpg",
        # "img_path": "/media/data5/zhangquan/clg/Anti-UAV-320-40/visible/test/20190925_111757_1_2_visibleI0007.jpg",
        # "img_path": "/media/data5/zhangquan/clg/Anti-UAV-320-40/visible/test/20190925_111757_1_8_visibleI0020.jpg",
        "levels": (40, 20, 10),
        "use_level": 40,  # 你想用哪一层的 grid 作用到原图（建议 40）
    }

    save_root = Path(params["save_dir"])
    save_dirs = create_save_dirs(save_root)

    # 1) 加载模型
    model_yolo = YOLO(params["weight"])
    model = copy.deepcopy(model_yolo.model).to(params["device"]).eval()
    print(f"✅ 模型加载完成：len(model.model) = {len(model.model)}")

    # 2) preprocess
    input_tensor, orig_rgb, orig_ir, pad_info = preprocess_6ch(
        params["img_path"], img_size=params["img_size"], device=params["device"]
    )

    # 3) 从 forward 输出里自动提取 grid40/grid20/grid10
    grid40, grid20, grid10 = extract_multiscale_grids(model, input_tensor, levels=params["levels"])
    print("✅ 找到 grids:",
          f"grid40={tuple(grid40.shape)}, grid20={tuple(grid20.shape)}, grid10={tuple(grid10.shape)}")

    # 4) 选一层 grid 上采样到 320×320
    if params["use_level"] == 40:
        grid_sel = grid40
    elif params["use_level"] == 20:
        grid_sel = grid20
    elif params["use_level"] == 10:
        grid_sel = grid10
    else:
        raise ValueError("use_level 必须是 40/20/10")

    grid_up = upsample_grid_to_img(grid_sel, target_hw=(params["img_size"], params["img_size"]))  # [1,320,320,2]
    print(f"✅ grid 上采样完成：{tuple(grid_sel.shape)} -> {tuple(grid_up.shape)}")

    # 5) 用 grid_up warp 原图 RGB（IR 不动，仅叠加对比）
    print("🔄 开始用 MultiScaleCascadeAligner 的 grid 对齐原图 RGB ...")
    aligned_rgb = warp_original_with_grid(
        orig_bgr=orig_rgb,
        grid_hw2=grid_up[0],
        pad_info=pad_info,
        img_size=params["img_size"],
        align_corners=False,          # 必须与你训练一致
        device=params["device"],
    )

    # 6) 保存对比图
    print("💾 保存对比图 ...")
    save_all_comparison_images(orig_rgb, orig_ir, aligned_rgb, params["img_path"], save_dirs, params["weight"], params["use_level"])

    print("\n🎉 完成！输出目录：", save_root)

    # ===================== 使用说明 =====================
    # 1) 如果你发现对齐“方向完全反了”，通常不是加减号问题，而是你拿到的 grid 不是最终 out->in 的 grid。
    #    你可以先把 use_level=40 固定，看是否合理。
    #
    # 2) 如果你 forward 输出结构改变导致找不到 grid，会抛异常并打印候选 4D tensor shape，按那个排查。
    #
    # 3) 如果你想一次保存三层效果：把 use_level 依次设为 40/20/10 或者循环调用 warp_original_with_grid 即可。
    # ===================================================
