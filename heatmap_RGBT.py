import math
import warnings
import datetime
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')
import torch, yaml, cv2, os, shutil, sys, copy
import numpy as np

np.random.seed(0)
import matplotlib.pyplot as plt
from tqdm import trange
from PIL import Image
from ultralytics import YOLO
from ultralytics.nn.tasks import attempt_load_weights
from ultralytics.utils.torch_utils import intersect_dicts
from ultralytics.utils.ops import xywh2xyxy, non_max_suppression
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM, XGradCAM, EigenCAM, HiResCAM, LayerCAM, RandomCAM, EigenGradCAM, \
    AblationCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, scale_cam_image
from pytorch_grad_cam.activations_and_gradients import ActivationsAndGradients
from pathlib import Path


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    value = (114, 114, 114)
    channels = 3
    if len(im.shape) > 2:
        channels = im.shape[2]
    else:
        channels = 1
    if channels == 1:
        value = (114, 114, 114)
    elif channels == 3 or channels == 6:
        value = (114, 114, 114)
    elif channels == 4:
        value = (114, 114, 114, 114)
    else:
        value = (114, 114, 114)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)

    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=value)
    return im, ratio, (top, bottom, left, right)


class ActivationsAndGradients:
    def __init__(self, model, target_layers, reshape_transform):
        self.model = model
        self.gradients = []
        self.activations = []
        self.reshape_transform = reshape_transform
        self.handles = []
        for target_layer in target_layers:
            self.handles.append(target_layer.register_forward_hook(self.save_activation))
            self.handles.append(target_layer.register_forward_hook(self.save_gradient))

    def save_activation(self, module, input, output):
        activation = output
        if self.reshape_transform is not None:
            activation = self.reshape_transform(activation)
        self.activations.append(activation.cpu().detach())

    def save_gradient(self, module, input, output):
        if not hasattr(output, "requires_grad") or not output.requires_grad:
            return

        def _store_grad(grad):
            if self.reshape_transform is not None:
                grad = self.reshape_transform(grad)
            self.gradients = [grad.cpu().detach()] + self.gradients

        output.register_hook(_store_grad)

    def post_process(self, result):
        if self.model.end2end:
            logits_ = result[:, :, 4:]
            boxes_ = result[:, :, :4]
            sorted, indices = torch.sort(logits_[:, :, 0], descending=True)
            return logits_[0][indices[0]], boxes_[0][indices[0]]
        elif self.model.task == 'detect':
            logits_ = result[:, 4:]
            boxes_ = result[:, :4]
            sorted, indices = torch.sort(logits_.max(1)[0], descending=True)
            return torch.transpose(logits_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]]
        elif self.model.task == 'segment':
            logits_ = result[0][:, 4:4 + self.model.nc]
            boxes_ = result[0][:, :4]
            mask_p, mask_nm = result[1][2].squeeze(), result[1][1].squeeze().transpose(1, 0)
            c, h, w = mask_p.size()
            mask = (mask_nm @ mask_p.view(c, -1))
            sorted, indices = torch.sort(logits_.max(1)[0], descending=True)
            return torch.transpose(logits_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]], mask[indices[0]]
        elif self.model.task == 'pose':
            logits_ = result[:, 4:4 + self.model.nc]
            boxes_ = result[:, :4]
            poses_ = result[:, 4 + self.model.nc:]
            sorted, indices = torch.sort(logits_.max(1)[0], descending=True)
            return torch.transpose(logits_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(poses_[0], dim0=0, dim1=1)[indices[0]]
        elif self.model.task == 'obb':
            logits_ = result[:, 4:4 + self.model.nc]
            boxes_ = result[:, :4]
            angles_ = result[:, 4 + self.model.nc:]
            sorted, indices = torch.sort(logits_.max(1)[0], descending=True)
            return torch.transpose(logits_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(angles_[0], dim0=0, dim1=1)[indices[0]]
        elif self.model.task == 'classify':
            return result[0]

    def __call__(self, x):
        self.gradients = []
        self.activations = []
        model_output = self.model(x)
        if self.model.task == 'detect':
            post_result, pre_post_boxes = self.post_process(model_output[0])
            return [[post_result, pre_post_boxes]]
        elif self.model.task == 'segment':
            post_result, pre_post_boxes, pre_post_mask = self.post_process(model_output)
            return [[post_result, pre_post_boxes, pre_post_mask]]
        elif self.model.task == 'pose':
            post_result, pre_post_boxes, pre_post_pose = self.post_process(model_output[0])
            return [[post_result, pre_post_boxes, pre_post_pose]]
        elif self.model.task == 'obb':
            post_result, pre_post_boxes, pre_post_angle = self.post_process(model_output[0])
            return [[post_result, pre_post_boxes, pre_post_angle]]
        elif self.model.task == 'classify':
            data = self.post_process(model_output)
            return [data]

    def release(self):
        for handle in self.handles:
            handle.remove()


class yolo_detect_target(torch.nn.Module):
    def __init__(self, ouput_type, conf, ratio, end2end) -> None:
        super().__init__()
        self.ouput_type = ouput_type
        self.conf = conf
        self.ratio = ratio
        self.end2end = end2end

    def forward(self, data):
        post_result, pre_post_boxes = data
        result = []
        for i in trange(int(post_result.size(0) * self.ratio)):
            if (self.end2end and float(post_result[i, 0]) < self.conf) or (not self.end2end and float(post_result[i].max()) < self.conf):
                break
            if self.ouput_type == 'class' or self.ouput_type == 'all':
                if self.end2end:
                    result.append(post_result[i, 0])
                else:
                    result.append(post_result[i].max())
            elif self.ouput_type == 'box' or self.ouput_type == 'all':
                for j in range(4):
                    result.append(pre_post_boxes[i, j])
        return sum(result)


class yolo_segment_target(yolo_detect_target):
    def __init__(self, ouput_type, conf, ratio, end2end):
        super().__init__(ouput_type, conf, ratio, end2end)

    def forward(self, data):
        post_result, pre_post_boxes, pre_post_mask = data
        result = []
        for i in trange(int(post_result.size(0) * self.ratio)):
            if float(post_result[i].max()) < self.conf:
                break
            if self.ouput_type == 'class' or self.ouput_type == 'all':
                result.append(post_result[i].max())
            elif self.ouput_type == 'box' or self.ouput_type == 'all':
                for j in range(4):
                    result.append(pre_post_boxes[i, j])
            elif self.ouput_type == 'segment' or self.ouput_type == 'all':
                result.append(pre_post_mask[i].mean())
        return sum(result)


class yolo_pose_target(yolo_detect_target):
    def __init__(self, ouput_type, conf, ratio, end2end):
        super().__init__(ouput_type, conf, ratio, end2end)

    def forward(self, data):
        post_result, pre_post_boxes, pre_post_pose = data
        result = []
        for i in trange(int(post_result.size(0) * self.ratio)):
            if float(post_result[i].max()) < self.conf:
                break
            if self.ouput_type == 'class' or self.ouput_type == 'all':
                result.append(post_result[i].max())
            elif self.ouput_type == 'box' or self.ouput_type == 'all':
                for j in range(4):
                    result.append(pre_post_boxes[i, j])
            elif self.ouput_type == 'pose' or self.ouput_type == 'all':
                result.append(pre_post_pose[i].mean())
        return sum(result)


class yolo_obb_target(yolo_detect_target):
    def __init__(self, ouput_type, conf, ratio, end2end):
        super().__init__(ouput_type, conf, ratio, end2end)

    def forward(self, data):
        post_result, pre_post_boxes, pre_post_angle = data
        result = []
        for i in trange(int(post_result.size(0) * self.ratio)):
            if float(post_result[i].max()) < self.conf:
                break
            if self.ouput_type == 'class' or self.ouput_type == 'all':
                result.append(post_result[i].max())
            elif self.ouput_type == 'box' or self.ouput_type == 'all':
                for j in range(4):
                    result.append(pre_post_boxes[i, j])
            elif self.ouput_type == 'obb' or self.ouput_type == 'all':
                result.append(pre_post_angle[i])
        return sum(result)


class yolo_classify_target(yolo_detect_target):
    def __init__(self, ouput_type, conf, ratio, end2end):
        super().__init__(ouput_type, conf, ratio, end2end)

    def forward(self, data):
        return data.max()


class yolo_heatmap:
    def __init__(self, weight, device, method, layers, backward_type, conf_threshold, ratio, show_result, renormalize,
                 task, img_size, use_simotm='RGBRGB6C', channels=6, cam_on_infrared=False, cam_alpha=0.4):
        self.layers = layers
        device = torch.device(device)
        self.weight_path = weight
        model_yolo = YOLO(weight)
        self.model_names = model_yolo.names
        print(f'model class info:{self.model_names}')
        self.model = copy.deepcopy(model_yolo.model)
        self.model.to(device)
        self.model.info()
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.model.eval()
        self.use_simotm = use_simotm
        self.channels = channels
        self.model.task = task
        if not hasattr(self.model, 'end2end'):
            self.model.end2end = False

        # 初始化目标函数
        if task == 'detect':
            self.target = yolo_detect_target(backward_type, conf_threshold, ratio, self.model.end2end)
        elif task == 'segment':
            self.target = yolo_segment_target(backward_type, conf_threshold, ratio, self.model.end2end)
        elif task == 'pose':
            self.target = yolo_pose_target(backward_type, conf_threshold, ratio, self.model.end2end)
        elif task == 'obb':
            self.target = yolo_obb_target(backward_type, conf_threshold, ratio, self.model.end2end)
        elif task == 'classify':
            self.target = yolo_classify_target(backward_type, conf_threshold, ratio, self.model.end2end)
        else:
            raise Exception(f"not support task({task}).")

        print("len(model.model):", len(self.model.model))
        self.device = device
        self.method_name = method
        self.conf_threshold = conf_threshold
        self.ratio = ratio
        self.show_result = show_result
        self.renormalize = renormalize
        self.task = task
        self.img_size = img_size
        self.model_yolo = model_yolo
        self.model_name = os.path.basename(os.path.dirname(os.path.dirname(self.weight_path)))
        
        # 新增参数：控制热力图叠加目标和透明度
        self.cam_on_infrared = cam_on_infrared  # True: 叠加在红外图，False: 叠加在可见光图
        self.cam_alpha = cam_alpha  # 热力图透明度（0~1）

    def _init_cam_method(self, layer):
        target_layers = [self.model.model[layer]]
        cam_method = eval(self.method_name)(self.model, target_layers)
        cam_method.activations_and_grads = ActivationsAndGradients(self.model, target_layers, None)
        return cam_method

    def post_process(self, result):
        result = non_max_suppression(result, conf_thres=self.conf_threshold, iou_thres=0.65)[0]
        return result

    def draw_detections(self, box, color, name, img):
        xmin, ymin, xmax, ymax = list(map(int, list(box)))
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), tuple(int(x) for x in color), 2)
        cv2.putText(img, str(name), (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, tuple(int(x) for x in color), 2,
                    lineType=cv2.LINE_AA)
        return img

    def renormalize_cam_in_bounding_boxes(self, boxes, image_float_np, grayscale_cam):
        renormalized_cam = np.zeros(grayscale_cam.shape, dtype=np.float32)
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(grayscale_cam.shape[1] - 1, x2), min(grayscale_cam.shape[0] - 1, y2)
            renormalized_cam[y1:y2, x1:x2] = scale_cam_image(grayscale_cam[y1:y2, x1:x2].copy())
        renormalized_cam = scale_cam_image(renormalized_cam)
        eigencam_image_renormalized = show_cam_on_image(image_float_np, renormalized_cam, use_rgb=True)
        return eigencam_image_renormalized

    def process_single_image(self, img_path, root_save_dir):
        f = img_path
        try:
            # 1. 读取可见光图（模型推理用）
            if self.use_simotm == 'Gray2BGR':
                im_visible = cv2.imread(f)
            elif self.use_simotm == 'Gray':
                im_visible = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            elif self.use_simotm == 'Gray16bit':
                im_visible = cv2.imread(f, cv2.IMREAD_UNCHANGED)
                im_visible = im.astype(np.float32)
            elif self.use_simotm == 'RGBT':
                im_visible = cv2.imread(f)
                im_infrared_raw = cv2.imread(f.replace('visible', 'infrared'), cv2.IMREAD_GRAYSCALE)
                if im_visible is None or im_infrared_raw is None:
                    raise FileNotFoundError(f"Image Not Found: {f} or {f.replace('visible', 'infrared')}")
            elif self.use_simotm == 'RGBRGB6C':
                im_visible = cv2.imread(f)
                im_infrared_raw = cv2.imread(f.replace('visible', 'infrared'))
                if im_visible is None or im_infrared_raw is None:
                    raise FileNotFoundError(f"Image Not Found: {f} or {f.replace('visible', 'infrared')}")
            else:
                im_visible = cv2.imread(f)
            
            # 2. 准备模型输入的图像（保持原有逻辑）
            if self.use_simotm == 'RGBT':
                h_vis, w_vis = im_visible.shape[:2]
                h_inf, w_inf = im_infrared_raw.shape[:2]
                if h_vis != h_inf or w_vis != w_inf:
                    r_vis = self.img_size / max(h_vis, w_vis)
                    r_inf = self.img_size / max(h_inf, w_inf)
                    if r_vis != 1:
                        interp = cv2.INTER_LINEAR if r_vis > 1 else cv2.INTER_AREA
                        im_visible = cv2.resize(im_visible, (
                            min(math.ceil(w_vis * r_vis), self.img_size), min(math.ceil(h_vis * r_vis), self.img_size)),
                                                interpolation=interp)
                    if r_inf != 1:
                        interp = cv2.INTER_LINEAR if r_inf > 1 else cv2.INTER_AREA
                        im_infrared_raw = cv2.resize(im_infrared_raw, (
                            min(math.ceil(w_inf * r_inf), self.img_size), min(math.ceil(h_inf * r_inf), self.img_size)),
                                                 interpolation=interp)
                b, g, r = cv2.split(im_visible)
                im_model = cv2.merge((b, g, r, im_infrared_raw))
            elif self.use_simotm == 'RGBRGB6C':
                h_vis, w_vis = im_visible.shape[:2]
                h_inf, w_inf = im_infrared_raw.shape[:2]
                if h_vis != h_inf or w_vis != w_inf:
                    r_vis = self.img_size / max(h_vis, w_vis)
                    r_inf = self.img_size / max(h_inf, w_inf)
                    if r_vis != 1:
                        interp = cv2.INTER_LINEAR if r_vis > 1 else cv2.INTER_AREA
                        im_visible = cv2.resize(im_visible, (
                            min(math.ceil(w_vis * r_vis), self.img_size), min(math.ceil(h_vis * r_vis), self.img_size)),
                                                interpolation=interp)
                    if r_inf != 1:
                        interp = cv2.INTER_LINEAR if r_inf > 1 else cv2.INTER_AREA
                        im_infrared_raw = cv2.resize(im_infrared_raw, (
                            min(math.ceil(w_inf * r_inf), self.img_size), min(math.ceil(h_inf * r_inf), self.img_size)),
                                                 interpolation=interp)
                b, g, r = cv2.split(im_visible)
                b2, g2, r2 = cv2.split(im_infrared_raw)
                im_model = cv2.merge((b, g, r, b2, g2, r2))
            else:
                im_model = im_visible.copy()
            
            # 3. 预处理模型输入图像
            img = im_model
            src_w, src_h = img.shape[1], img.shape[0]
            img, _, (top, bottom, left, right) = letterbox(img, new_shape=(self.img_size, self.img_size), auto=True)
            dst_w, dst_h = img.shape[1], img.shape[0]

            if len(img.shape) < 3:
                img = np.expand_dims(img, -1)
            if img.shape[2] == 1:
                img = np.ascontiguousarray(img.transpose(2, 0, 1))
            elif img.shape[2] == 4:
                img3c = np.ascontiguousarray(img.transpose(2, 0, 1)[:3, :, :][::-1])
                img1c = img.transpose(2, 0, 1)[-1:, :, :]
                img = np.concatenate((img3c, img1c), axis=0)
            elif img.shape[2] == 6:
                img3c = np.ascontiguousarray(img.transpose(2, 0, 1)[:3, :, :][::-1])
                img3c2 = np.ascontiguousarray(img.transpose(2, 0, 1)[3:, :, :][::-1])
                img = np.concatenate((img3c, img3c2), axis=0)
            else:
                img = np.ascontiguousarray(img.transpose(2, 0, 1)[::-1])
            
            img = np.float32(img) / 255.0
            tensor = torch.from_numpy(img).unsqueeze(0).to(self.device)

            # 4. 执行YOLO推理（只执行一次）
            pred = self.model_yolo.predict(img_path, conf=self.conf_threshold, iou=0.7, use_simotm=self.use_simotm,
                                           channels=self.channels)[0]
            resize_results(pred, (src_h, src_w), (dst_h, dst_w))

            # 5. 准备热力图叠加的基础图像（visible/infrared）
            if self.cam_on_infrared:
                # 读取并预处理红外图（用于叠加热力图）
                cam_base_img = im_infrared_raw
                # 灰度图转RGB（兼容show_cam_on_image）
                if len(cam_base_img.shape) == 2:
                    cam_base_img = cv2.cvtColor(cam_base_img, cv2.COLOR_GRAY2RGB)
            else:
                # 使用可见光图作为基础
                cam_base_img = im_visible
            
            # 对基础图像做相同的letterbox处理（保证和热力图尺寸一致）
            cam_base_img, _, (top_cam, bottom_cam, left_cam, right_cam) = letterbox(
                cam_base_img, new_shape=(self.img_size, self.img_size), auto=True
            )
            # 归一化（符合show_cam_on_image要求）
            cam_base_img_float = cam_base_img.astype(np.float32) / 255.0

            # 6. 创建图片专属文件夹
            img_basename = Path(img_path).stem
            img_save_dir = os.path.join(root_save_dir, img_basename)
            os.makedirs(img_save_dir, exist_ok=True)

            # 7. 为每个layer生成独立热力图
            for layer in self.layers:
                try:
                    cam_method = self._init_cam_method(layer)
                    grayscale_cam = cam_method(tensor, [self.target])
                    grayscale_cam = grayscale_cam[0, :]
                    
                    # 生成原始热力图
                    cam_image_raw = show_cam_on_image(cam_base_img_float, grayscale_cam, use_rgb=True)
                    # 调整透明度融合
                    cam_image = cv2.addWeighted(
                        cam_image_raw, self.cam_alpha, 
                        cam_base_img, 1 - self.cam_alpha, 0
                    )
                    
                    # 可选：renormalize（仅在检测框内显示热力图）
                    if self.renormalize and self.task in ['detect', 'segment', 'pose']:
                        # 重新计算renormalize后的热力图
                        renormalized_cam_raw = self.renormalize_cam_in_bounding_boxes(
                            pred.boxes.xyxy.cpu().detach().numpy().astype(np.int32),
                            cam_base_img_float,
                            grayscale_cam
                        )
                        # 融合透明度
                        cam_image = cv2.addWeighted(
                            renormalized_cam_raw, self.cam_alpha,
                            cam_base_img, 1 - self.cam_alpha, 0
                        )
                    
                    # 可选：绘制检测框
                    if self.show_result:
                        cam_image = pred.plot(img=cam_image, conf=True, font_size=None, 
                                            line_width=None, labels=False, use_simotm=self.use_simotm)
                    
                    # 去掉padding边界
                    cam_image = cam_image[top_cam:cam_image.shape[0] - bottom_cam, 
                                         left_cam:cam_image.shape[1] - right_cam]
                    
                    # 8. 构造文件名（增加红外/可见光标识）
                    img_ext = Path(img_path).suffix
                    cam_type = "infrared" if self.cam_on_infrared else "visible"
                    save_filename = f"{self.model_name}_layer-{layer}_method-{self.method_name}_cam-on-{cam_type}_alpha-{self.cam_alpha}{img_ext}"
                    save_path = os.path.join(img_save_dir, save_filename)
                    
                    # 保存图像
                    cam_image = Image.fromarray(cam_image)
                    cam_image.save(save_path)
                    print(f"已保存热力图：{save_path}")
                    
                    cam_method.activations_and_grads.release()
                except Exception as e:
                    print(f"处理层 {layer} 失败：{e}")
                    continue
        except Exception as e:
            print(f"处理图片 {img_path} 失败：{e}")
            return

    def __call__(self, input_path, root_save_dir="heatmap_result"):
        input_path = Path(input_path)
        if input_path.is_dir():
            input_dir_name = input_path.name
            total_save_dir = os.path.join(root_save_dir, input_dir_name)
        else:
            total_save_dir = root_save_dir
        
        os.makedirs(total_save_dir, exist_ok=True)

        if input_path.is_dir():
            img_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
            for img_file in input_path.iterdir():
                if img_file.suffix.lower() in img_extensions:
                    self.process_single_image(str(img_file), total_save_dir)
        else:
            self.process_single_image(str(input_path), total_save_dir)


def resize_results(results, orig_shape, target_shape):
    if len(results.boxes) == 0:
        return results
    boxes = results.boxes.data.clone()
    orig_h, orig_w = orig_shape
    target_h, target_w = target_shape
    scale_h = target_h / orig_h
    scale_w = target_w / orig_w
    boxes[:, [0, 2]] *= scale_w
    boxes[:, [1, 3]] *= scale_h
    results.update(boxes=boxes)
    if hasattr(results, 'orig_shape'):
        results.orig_shape = target_shape
    return results


def get_params():
    params = {
        # "weight":"/home/zhangquan/clg/yolocmssm2/sigleModal/rtdetr-resnet50/weights/best.pt",
        # "weight":"/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/512batch-align+hg0.9-320/weights/best.pt",
        # "weight":"/home/zhangquan/clg/yolocmssm2/sigleModal/hyper-yolo2/weights/best.pt",
        # "weight":"/home/zhangquan/clg/yolocmssm2/sigleModal/yolov8s/weights/best.pt",
        # "weight":"/home/zhangquan/clg/yolocmssm2/sigleModal/yolov5s/weights/best.pt",
        # "weight":"/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/200epoch-DEYOLOs-512batch/weights/best.pt",
        # "weight":"/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/ICAfusion/weights/best.pt",
        # "weight":"/home/zhangquan/clg/yolocmssm2/sigleModal/yolo13s/weights/best.pt",
        "weight":"/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/512batch-hgs0.5-3202/weights/best.pt",
        # "weight":"/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/512batch-yolov8s-RGBT-midfusion2/weights/best.pt",
        'device': 'cuda:0',
        'method': 'XGradCAM', #GradCAMPlusPlus, GradCAM, XGradCAM, EigenCAM, HiResCAM, LayerCAM, RandomCAM, EigenGradCAM
        # 'layers': [4,6,8,10,14,16,18,20],
        'layers': [29],
        # 'layers': [57],
        # 'layers': [45],
        # 'layers': [16],
        'backward_type': 'all',
        'conf_threshold': 0.2,
        'ratio': 0.02,
        'show_result': True, #绘制检测框
        'renormalize': False, #热力图限制在检测框内
        'task': 'detect',
        'img_size': 320,
        'channels': 6,
        'use_simotm': 'RGBRGB6C',
        'cam_on_infrared': True,  # True: 叠加在红外图，False: 叠加在可见光图
        'cam_alpha': 1  # 热力图透明度（0.3~0.5最佳）
    }
    return params


if __name__ == '__main__':
    model = yolo_heatmap(**get_params())
    # 处理文件夹（输入仍为visible路径）
    model(r"/home/zhangquan/clg/yolocmssm2/hard2/visible")