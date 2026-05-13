import torch
import torch.nn as nn
from .Efficientvit import Encoder_Efficientvit
from .Efficientvit import Encoder_RGBT_Efficientvit
# from models.decoder.MLP import Decoder_MLP
# from models.decoder.MLP_plus import Decoder_MLP_plus
# from models.decoder.MLP_antiUAV import Detector_AntiUAV
import torch.nn.functional as F
# from proposed.fuison_strategy.base_fusion import Fusion_Module
# from .fusion import SS2D_rgbt #Fusion_Module, RGBAdjuster
# from models.decoder.DeepLabV3 import DeepLabHeadV3Plus
from .conv import Conv

"""
class CMSSM(nn.Module):
    def __init__(self, mode='b1', inputs='rgbt', n_class=1, fusion_mode='CM-SSM', norm_fuse=nn.BatchNorm2d):
        super(CMSSM, self).__init__()
        self.fusion_mode = fusion_mode
        if mode == 'b0':
            channels = [16, 32, 64, 128]
            emb_c = 128
        elif mode == 'b1':
            channels = [32, 64, 128, 256]
            emb_c = 256
        elif mode == 'b2':
            channels = [48, 96, 192, 384]
            emb_c = 256
        elif mode in ['b3', 'l1', 'l2']:
            channels = [64, 128, 256, 512]
            emb_c = 768
        self.inputs = inputs
        if inputs == 'unimodal':
            self.encoder = Encoder_Efficientvit(mode=mode)
        if inputs == 'rgbt':
            self.encoder = Encoder_RGBT_Efficientvit(mode=mode)
            if 'rgbCenter' in fusion_mode:
                self.center_predictor = CenterPredictor(channels=channels[1:])
            if 'offset' in fusion_mode:
                self.adjuster = RGBAdjuster(channels=channels[1:])
            self.fusion_module = Fusion_Module(fusion_mode=fusion_mode, channels=channels)
        # self.decoder = Detector_AntiUAV(in_channels=channels, embed_dim=emb_c, num_classes=n_class)
        # self.decoder = Decoder_MLP(in_channels=channels, embed_dim=emb_c, num_classes=n_class)
        # self.decoder = DeepLabHeadV3Plus(in_channels=channels[-1], low_level_channels=channels[0], num_classes=12)

    def forward(self, x):
        rgb = x[0]
        t = x[1]
        # print("rgb.shape",rgb.shape)#([1, 3, 256, 256])
        # print("t.shape",t.shape)#([1, 3, 256, 256])
        if t == None:
            t = rgb
        if self.inputs == 'unimodal':
            fusions = self.encoder(t)
            # print("fusion.shape",fusions[0].shape)#([1, 32, 64, 64])
            # print("fusion.shape",fusions[1].shape)#([1, 64, 32, 32])
            # print("fusion.shape",fusions[2].shape)#([1, 128, 16, 16])
            # print("fusion.shape",fusions[3].shape)#([1, 256, 8, 8])
            return fusions[1:],None,None
        else:
            f_rgb, f_t = self.encoder(rgb, t)
            if 'rgbCenter' in self.fusion_mode:
                center_points = self.center_predictor(f_rgb[1:])
            if 'offset' in self.fusion_mode:
                f_rgb, f_t, txtys = self.adjuster(f_rgb[1:], f_t[1:])
                # print("f_rgb.shape",f_rgb[0].shape)#([1, 32, 64, 64])
                # print("f_rgb.shape",f_rgb[1].shape)#([1, 64, 32, 32])
                # print("f_rgb.shape",f_rgb[2].shape)#([1, 128, 16, 16])
                # print("f_rgb.shape",f_rgb[3].shape)#([1, 256, 8, 8])
                fusions = self.fusion_module(f_rgb, f_t)
                # if not self.training:
                #     print("txtys111111111:",txtys)
                return fusions,txtys,center_points
            else:
                fusions = self.fusion_module(f_rgb[1:], f_t[1:])
                return fusions,None,None
        # print("fusion.shape",fusions[0].shape)#([1, 32, 64, 64])
        # print("fusion.shape",fusions[1].shape)#([1, 64, 32, 32])
        # print("fusion.shape",fusions[2].shape)#([1, 128, 16, 16])
        # print("fusion.shape",fusions[3].shape)#([1, 256, 8, 8])

        # print("len(txtys):", len(txtys))
        # print("txtys:", txtys)
        # print("txtys[0].shape:", txtys[0].shape) #[B,2]
        # print("txtys[1].shape:", txtys[1].shape)
        # print("txtys[2].shape:", txtys[2].shape)
        
class CenterPredictor(nn.Module):
    def __init__(self, channels=[64, 128, 256]):
        super().__init__()
        self.predict_heads = nn.ModuleList()  # 每层的局部非线性像素级预测头
        
        for in_ch in channels:
            self.predict_heads.append(
                    nn.Sequential(
                    nn.Conv2d(in_ch, in_ch, 3, padding=1),
                    nn.BatchNorm2d(in_ch),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(in_ch, 2),
                    nn.sigmoid()
                )
            )
   

    def forward(self, rgb):
        center_points = []
        for i in range(len(rgb)):
            xy = self.predict_heads[i](rgb[i])
            center_points.append(xy)
        
        return center_points
"""

"""
class CRF(nn.Module):
    def __init__(self, channel, use_centerPoint=True, use_RGBAdjuster=True, n_class=1, norm_fuse=nn.BatchNorm2d):
        super(CRF, self).__init__()

        self.use_centerPoint = use_centerPoint
        self.use_RGBAdjuster = use_RGBAdjuster

        if self.use_centerPoint:
            self.center_predictor = CenterPredictor(channels=channel)
        if self.use_RGBAdjuster:
            self.adjuster = RGBAdjuster(channels=channel)
        self.fusion_module = Fusion_Module(channel=channel)

    def forward(self, x):
        rgb = x[0]
        t = x[1]
        print("rgb.shape",rgb.shape)#([1, 3, 256, 256])
        print("t.shape",t.shape)#([1, 3, 256, 256])

        center_point = None
        txty = None
        if self.use_centerPoint:
            center_point = self.center_predictor(rgb)
        if self.use_RGBAdjuster:
            f_rgb, f_t, txty = self.adjuster(f_rgb, f_t)
            # print("f_rgb.shape",f_rgb[0].shape)#([1, 32, 64, 64])
            # print("f_rgb.shape",f_rgb[1].shape)#([1, 64, 32, 32])
            # print("f_rgb.shape",f_rgb[2].shape)#([1, 128, 16, 16])
            # print("f_rgb.shape",f_rgb[3].shape)#([1, 256, 8, 8])
        fusion = self.fusion_module(f_rgb, f_t)
            # if not self.training:
            #     print("txtys111111111:",txtys)
        return fusion,txty,center_point

        # print("fusion.shape",fusions[0].shape)#([1, 32, 64, 64])
        # print("fusion.shape",fusions[1].shape)#([1, 64, 32, 32])
        # print("fusion.shape",fusions[2].shape)#([1, 128, 16, 16])
        # print("fusion.shape",fusions[3].shape)#([1, 256, 8, 8])

        # print("len(txtys):", len(txtys))
        # print("txtys:", txtys)
        # print("txtys[0].shape:", txtys[0].shape) #[B,2]
        # print("txtys[1].shape:", txtys[1].shape)
        # print("txtys[2].shape:", txtys[2].shape)
"""


class CenterPredictor(nn.Module):
    def __init__(self, channel=64):
        super().__init__()

        self.predict_heads= nn.Sequential(
                Conv(in_ch, in_ch//2, k=3, p=1),
                Conv(in_ch//2, in_ch//2, k=3, p=1),              # <<< 新增：增强非线性
                Conv(in_ch//2, in_ch, k=3, p=1),               # <<< 新增：再提一层特征
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(channel, 2),
                nn.Sigmoid()
            ) 

    def forward(self, rgb):
        return self.predict_heads(rgb.detach())

class ExistPredictor(nn.Module):
    def __init__(self, in_ch=64):
        super().__init__()
        
        # 为每层创建仿射预测头（带物理约束）
        self.exist_heads=nn.Sequential(
                Conv(in_ch, in_ch//2, k=3, p=1),
                Conv(in_ch//2, in_ch//2, k=3, p=1),              # <<< 新增：增强非线性
                Conv(in_ch//2, in_ch, k=3, p=1, act=False),               # <<< 新增：再提一层特征
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(in_ch, 1),
                nn.Sigmoid()  
            )
    def forward(self, rgb):   
        exist = self.exist_heads(rgb.detach())  # [B,1]
         
        return exist  # 
   

##全局仿射变换预测

import torch
import torch.nn as nn
import torch.nn.functional as F
"""
class AffinePredictor(nn.Module):
    def __init__(self, in_ch=64, kernel_size=3, padding=1):
        super().__init__()
        
        # 仿射预测头：保持原有高效特征提取结构，新增Dropout提升泛化性
        self.affine_heads = nn.Sequential(
            nn.Conv2d(2 * in_ch, 2 * in_ch, kernel_size, padding=padding),
            nn.BatchNorm2d(2 * in_ch),
            nn.ReLU(inplace=True),  # inplace=True 节省内存
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.1),  # 新增：轻微Dropout防止过拟合，不影响特征表达
            nn.Linear(2 * in_ch, 6)  # 2*in_ch: IR+加权RGB融合后通道数
        )
        
        # **物理先验约束参数（可学习，优化后参数范围更合理）**
        # a/d：缩放/旋转参数，约束在 [0.8, 1.2]（1.0上下对称波动，支持放大/缩小）
        self.scale_a = nn.Parameter(torch.tensor([0.2]))
        self.scale_d = nn.Parameter(torch.tensor([0.2]))
        # b/c：剪切参数，约束在 [-0.05, 0.05]（微小剪切，避免特征失真）
        self.scale_b = nn.Parameter(torch.tensor([0.05]))
        self.scale_c = nn.Parameter(torch.tensor([0.05]))
        # tx/ty：平移参数，约束在 [-1, 1]（适配F.affine_grid的尺度要求，可按需调整scale）
        # 若仅需小幅平移，可将scale_tx/ty改为0.2，约束在 [-0.2, 0.2]
        self.scale_tx = nn.Parameter(torch.tensor([-0.2]))
        self.scale_ty = nn.Parameter(torch.tensor([-0.2]))
        # 偏置参数：初始为恒等变换参数，保证训练初期稳定
        self.bias_a = nn.Parameter(torch.tensor([1.0]))
        self.bias_d = nn.Parameter(torch.tensor([1.0]))
        self.bias_b = nn.Parameter(torch.tensor([0.0]))
        self.bias_c = nn.Parameter(torch.tensor([0.0]))
        self.bias_tx = nn.Parameter(torch.tensor([0.0]))
        self.bias_ty = nn.Parameter(torch.tensor([0.0]))

        # 恒等变换初始化：保留原有合理设计，避免训练初期几何变形
        last_linear = None
        for m in self.affine_heads.modules():
            if isinstance(m, nn.Linear):
                last_linear = m

        if last_linear is not None:
            # 权重初始化为微小扰动，避免初始参数波动过大
            nn.init.normal_(last_linear.weight, mean=0.0, std=1e-4)
            # bias初始化为恒等变换：[a=1, b=0, c=0, d=1, tx=0, ty=0]
            last_linear.bias.data = torch.tensor(
                [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                dtype=last_linear.bias.dtype,
                device=last_linear.bias.device  # 新增：指定设备，避免多GPU/CPU不兼容
            )
    
    def forward(self, fused):      
        # 提取原始6维仿射参数
        affine_params_raw = self.affine_heads(fused)  # [B, 6]
        
        # 应用物理先验约束（优化后：参数范围更合理，计算更严谨）
        # 1. a/d：sigmoid约束为正，且通过计算实现1.0上下对称波动（[0.8, 1.2]）
        a = torch.sigmoid(affine_params_raw[:, 0]) * 2 * self.scale_a + (self.bias_a - self.scale_a)
        d = torch.sigmoid(affine_params_raw[:, 3]) * 2 * self.scale_d + (self.bias_d - self.scale_d)
        
        # 2. b/c：tanh约束为对称小范围，避免严重剪切变形
        b = torch.tanh(affine_params_raw[:, 1]) * self.scale_b + self.bias_b
        c = torch.tanh(affine_params_raw[:, 2]) * self.scale_c + self.bias_c
        
        # 3. tx/ty：tanh约束在[-1, 1]（适配F.affine_grid），支持正负平移
        tx = torch.tanh(affine_params_raw[:, 4]) * self.scale_tx + self.bias_tx
        ty = torch.tanh(affine_params_raw[:, 5]) * self.scale_ty + self.bias_ty
        
        # 拼接成最终6维仿射参数 [B, 6]
        affine_params = torch.stack([a, b, c, d, tx, ty], dim=1)
    
        return affine_params

        # return affine_params_raw
"""
# ##局部非线性像素级微调（“取值相对宽/高比例”）
# class LocalOffsetPredictor(nn.Module):
#     def __init__(self, in_ch):
#         super(LocalOffsetPredictor, self).__init__()
#         self.conv_offset = nn.Conv2d(in_ch*2, 2, kernel_size=3, padding=1)  # 输出两个通道，分别对应δx和δy
        
#     def forward(self, x):
#         offset = self.conv_offset(x)  # (N, 2, H, W)
#         offset = torch.tanh(offset) * 0.01  # 将偏移量限制在 [-0.01, 0.01]
#         return offset

from torchvision.ops import DeformConv2d
"""
class LocalOffsetPredictor(nn.Module):
    def __init__(self, in_ch, kernel_size=3, offset_scale=0.01):
        super().__init__()
        self.kernel_size = kernel_size
        self.offset_scale = offset_scale
        k2 = kernel_size * kernel_size

        # ### 修改行：DCNv2 offset+mask 预测头（输出 2k² + k²）
        self.offset_mask_conv = nn.Conv2d(in_ch * 2, 3 * k2, kernel_size=3, padding=1)

        # ### 修改行：真正执行几何变形的 DCN
        self.deform_conv = DeformConv2d(in_ch, in_ch, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.norm = nn.BatchNorm2d(in_ch)
        self.act = nn.ReLU(inplace=True)

        # ### 修改行：初始化为 0，使初始等价“无偏移”
        nn.init.constant_(self.offset_mask_conv.weight, 0.)
        nn.init.constant_(self.offset_mask_conv.bias, 0.)

    def predict(self, x_fused):

        out = self.offset_mask_conv(x_fused)
        k2 = self.kernel_size * self.kernel_size

        # ### 修改行：拆分 offset 和 mask
        offset = out[:, :2 * k2, :, :]
        mask   = out[:, 2 * k2:, :, :]

        # ### 修改行：数值约束（与你原 tanh*0.01 一致，但扩展到 2k² 通道）
        offset = torch.tanh(offset) * self.offset_scale
        mask   = torch.sigmoid(mask)
        return offset, mask

    @staticmethod
    def _resize_offset_mask(offset, mask, target_hw):

        B, C_off, H0, W0 = offset.shape
        H1, W1 = target_hw

        # ### 修改行：插值到目标尺寸
        offset_t = F.interpolate(offset, size=(H1, W1), mode="bilinear", align_corners=False)
        mask_t   = F.interpolate(mask,   size=(H1, W1), mode="bilinear", align_corners=False)

        # ### 修改行：dx/dy 缩放（非常关键，否则不同层位移物理含义不一致）
        sx = W1 / float(W0)
        sy = H1 / float(H0)
        offset_t[:, 0::2, :, :] = offset_t[:, 0::2, :, :] * sx  # dx
        offset_t[:, 1::2, :, :] = offset_t[:, 1::2, :, :] * sy  # dy
        return offset_t, mask_t

    def apply(self, feat_to_warp, offset, mask):
  
        # ### 修改行：若尺寸不同，内部自适配 resize + scale
        if offset.shape[-2:] != feat_to_warp.shape[-2:]:
            offset, mask = self._resize_offset_mask(offset, mask, feat_to_warp.shape[-2:])

        # ### 修改行：执行 DCN 变形
        y = self.deform_conv(feat_to_warp, offset, mask)
        y = self.act(self.norm(y))
        return y
"""
"""
class LocalOffsetPredictor(nn.Module):
    def __init__(self, in_ch, kernel_size=3):
        super().__init__()

        self.kernel_size = kernel_size
        k2 = kernel_size * kernel_size

        # ============================================================
        # ###【修改 1】offset + mask 预测头（DCNv2 规范）
        # 输出通道数 = 2*k*k (offset) + k*k (mask)
        # ============================================================
        self.offset_mask_conv = nn.Conv2d(
            in_ch * 2,
            3 * k2,
            kernel_size=3,
            padding=1
        )

        # ============================================================
        # ###【修改 2】可变形卷积，用于真正执行局部几何变形
        # ============================================================
        self.deform_conv = DeformConv2d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False
        )

        self.norm = nn.BatchNorm2d(in_ch)
        self.act = nn.ReLU(inplace=True)

        self._init_offset()

    def _init_offset(self):

        nn.init.constant_(self.offset_mask_conv.weight, 0.)
        nn.init.constant_(self.offset_mask_conv.bias, 0.)

    def forward(self, x, feat_to_warp):

        # ============================================================
        # ###【修改 4】预测 offset 与 mask
        # ============================================================
        # print("888888888888")
        out = self.offset_mask_conv(x)
        k2 = self.kernel_size * self.kernel_size

        offset = out[:, :2 * k2, :, :]          # (B, 2k², H, W)
        mask   = out[:, 2 * k2:, :, :]           # (B, k², H, W)
        mask   = torch.sigmoid(mask)

        # ============================================================
        # ###【修改 5】offset 数值约束（稳定训练）
        # 相对位移，[-0.01, 0.01]，与你原设定一致
        # ============================================================
        offset = torch.tanh(offset) * 0.05
        # offset = torch.tanh(offset)

        # ============================================================
        # ###【修改 6】执行可变形卷积（核心）
        # ============================================================
        # print("99999999999999")
        # print("feat_to_warp.shape：", torch.max(feat_to_warp), torch.min(feat_to_warp))
        # print("offset:",torch.max(offset), torch.min(offset))
        # print("mask:", torch.max(mask), torch.min(mask))
        warped_feat = self.deform_conv(
            feat_to_warp,
            offset,
            mask
        )

        # print("aaaaaaaaaaaaaaaaa")
        warped_feat = self.norm(warped_feat)
        warped_feat = self.act(warped_feat)

        return warped_feat
"""

"""
class AffinePredictor(nn.Module):
    def __init__(self, in_ch=64):
        super().__init__()
        
        # ==================== 修改点：更强的几何编码器 ====================
        self.net = nn.Sequential(
            Conv(2 * in_ch, in_ch, k=3, p=1),
            Conv(in_ch, in_ch//2, k=3, p=1),              # <<< 新增：增强非线性
            Conv(in_ch//2, in_ch, k=3, p=1),               # <<< 新增：再提一层特征
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, in_ch//2),                # <<< 新增：MLP hidden                       
            nn.Linear(in_ch//2, 6),
            torch.tanh()
        )
        
        # 初始化
        nn.init.normal_(self.net[-1].weight, mean=0, std=0.001)
        nn.init.zeros_(self.net[-1].bias)

    
    def forward(self, fused):
        # 检查输入
        # if torch.isnan(fused).any():
        #     print("NaN in input to SimpleDirectAffinePredictor")
        #     raise ValueError("Input contains NaN")
        # 直接预测，不做复杂约束
        params = self.net(fused)

        # 检查网络输出
        # if torch.isnan(params).any():
        #     print("NaN in net output")
        #     print("params:", params)
        #     raise ValueError("Net output contains NaN")
        
        # 只在最后简单约束一下范围
        # 分解参数
        # a = 1.0 + 0.2 * torch.tanh(params[:, 0])  # [0.8, 1.2]
        # d = 1.0 + 0.2 * torch.tanh(params[:, 3])
        # b = 0.05 * torch.tanh(params[:, 1])       # [-0.05, 0.05]
        # c = 0.05 * torch.tanh(params[:, 2])
        # tx = 0.6 * torch.tanh(params[:, 4])       # [-0.6, 0.6]
        # ty = 0.6 * torch.tanh(params[:, 5])
        
        # return torch.stack([a, b, c, d, tx, ty], dim=1)

        return params
"""

class AffinePredictor(nn.Module):
    def __init__(self, in_ch, kernel_size=3, use_dropout=False, scale=1.0):
        super(AffinePredictor, self).__init__()
        self._in_ch = in_ch 
        self._ksize = kernel_size
        self.dropout = use_dropout
        self.scale = scale

        # localization net 
        self.conv1 = nn.Conv2d(in_ch*2, 32, kernel_size=self._ksize, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=self._ksize, stride=1, padding=1, bias=False)
        # self.conv3 = nn.Conv2d(32, 32, kernel_size=self._ksize, stride=1, padding=1, bias=False)
        # self.conv4 = nn.Conv2d(32, 32, kernel_size=self._ksize, stride=1, padding=1, bias=False)
        # self.bn1 = nn.BatchNorm2d(32)
        # self.bn2 = nn.BatchNorm2d(32)
        # self.bn3 = nn.BatchNorm2d(32)
        # self.bn4 = nn.BatchNorm2d(32)

        self.fc1 = nn.Linear(32*5*5, 256)
        self.fc2 = nn.Linear(256, 6)
        
        # Initialize the weights/bias with identity transformation
        # self.fc2.weight.data.zero_()
        # self.fc2.bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, one_feat, another_feat): 
        feat = torch.cat((one_feat, another_feat), 1)
        
        x = F.relu(self.conv1(feat.detach()))
        # x = F.relu(self.conv1(feat))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        # x = F.max_pool2d(x, 2)
        x = F.adaptive_avg_pool2d(x, 5)
        x = x.view(-1, 32*5*5)
        if self.dropout:
            x = F.dropout(self.fc1(x), p=0.5)
            x = self.fc2(x)
            x = torch.tanh(x)
        else:
            x = self.fc1(x)
            x = self.fc2(x) # params [Nx6]
            x = torch.tanh(x)
        
        # x = x.view(-1, 2,3) # change it to the 2x3 matrix 
        # print(x.size())
        # print(self.scale)
        a = 1.0 + self.scale * x[:, 0]  # [0.8, 1.2]
        d = 1.0 + self.scale * x[:, 1]
        b = self.scale * x[:, 2]       # [-0.05, 0.05]
        c = self.scale * x[:, 3]
        tx = self.scale * x[:, 4]       # [-0.6, 0.6]
        ty = self.scale * x[:, 5]
        
        return torch.stack([a, b, c, d, tx, ty], dim=1)

        # return x



##局部非线性像素级微调
class LocalOffsetPredictor(nn.Module):
    def __init__(self, in_ch, offset_scale=0.01):
        super().__init__()
        self.offset_scale = offset_scale

        # 普通局部特征
        self.conv1 = Conv(in_ch, in_ch, k=3, p=1)

        # ==================== 关键：dilated conv ====================
        # dilation=2 -> 等效 5x5 感受野，但不降分辨率
        # self.conv_dilated = nn.Conv2d(
        #     in_ch, in_ch,
        #     kernel_size=3,
        #     padding=2,
        #     dilation=2,
        #     bias=False
        # )
        self.bn = nn.BatchNorm2d(in_ch)
        self.act = nn.SiLU(inplace=True)
        # ===========================================================

        # offset head（zero init，保证初始不动）
        self.offset_head = nn.Conv2d(in_ch, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)

    def forward(self, x):
        # f = self.conv1(x)
        # f = self.conv1(x.detach())
        # f = self.act(self.bn(self.conv_dilated(f)))
        f = self.act(self.bn(x))
        offset = self.offset_head(f)
        offset = torch.tanh(offset) * self.offset_scale
        return offset



##rgb图像矫正器
"""
class DepthwiseConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dw = Conv(in_ch, in_ch, k=3, p=1, g=in_ch)
        self.pw = Conv(in_ch, out_ch, k=1)
    
    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        return x
"""
import numpy as np

class RGBAdjuster(nn.Module):
    def __init__(self, channel=496, kernel_size=3, padding=1,
                 use_Affine=False, use_centerPoint=False, use_exist=False, use_weight_map=False, use_localOffset=False, num_features=5):
        super().__init__()
        
        self.use_Affine = use_Affine
        self.use_centerPoint = use_centerPoint
        self.use_exist = use_exist
        self.use_weight_map = use_weight_map
        self.use_localOffset = use_localOffset

        if num_features==5:
            channel_list=[16,64,128,128,256]  #592
        else:
            channel_list=[128,128,256] #后三层,512

        if self.use_Affine:
            self.affine_heads = AffinePredictor(channel//2)

        if use_centerPoint:
            self.centerPoint_heads = CenterPredictor(channel//2)
        if use_exist:
            self.uav_exist_heads = ExistPredictor(channel//2)
        if use_weight_map:
            self.weight_heads = nn.ModuleList()
            for i in range(num_features):
                self.weight_heads.append(nn.Sequential(
                    DepthwiseConv(channel_list[i], 1),
                    nn.Sigmoid()
                ))

        if use_localOffset:
            self.offset_heads = nn.ModuleList()
            for i in range(num_features):
                self.offset_heads.append(LocalOffsetPredictor(channel_list[i]*2))  # ### 修改行：使用支持 predict/apply 的 DCN 版本

        # ### 修改行：5层×2模态 => 10C，按 rgb5,ir5,rgb4,ir4,... 交错拼接后降到 2C（尺寸保持不变）
        self.cross_level_reduce = nn.Sequential(
            Conv(channel * 2, channel, k=1, p=0),  # 10C -> 2C
            Conv(channel, channel, k=3, p=1),  # 保持 H,W 不变
        )
        self.align_level_idx = num_features//2

        self.rgb_level_reduce = Conv(channel, channel//2, k=1, p=0)  # 10C -> 2C
        self.ir_level_reduce = Conv(channel, channel//2, k=1, p=0)  # 10C -> 2C

    def forward(self, x):#输入rgb5层特征图+ir5层
        # print("x[0].shape:", x[0].shape)  #([1, 16, 128, 128])
        # print("x[1].shape:", x[1].shape)  #([1, 64, 64, 64])
        # print("x[2].shape:", x[2].shape)  #([1, 128, 32, 32])
        # print("x[3].shape:", x[3].shape)  #([1, 128, 16, 16])
        # print("x[4].shape:", x[4].shape)  #[1, 256, 8, 8])
        num_features = len(x)//2
        rgb_feats, ir_feats = x[0:num_features], x[num_features:num_features*2]

        # ============================================================
        # 0) 以第3层作为对齐目标尺度（H3,W3）
        # ============================================================
        l3 = self.align_level_idx  # 通常=2
        rgb_l3 = rgb_feats[l3]
        B, C, Ht, Wt = rgb_l3.shape

        # ============================================================
        # 1) 5层 RGB/IR 统一对齐到第3层尺寸（pool2d / upsample）
        # ============================================================
        rgb_aligned, ir_aligned = [], []
        for i in range(num_features):
            rgb_aligned.append(self._align_to_hw(rgb_feats[i], (Ht, Wt)))  # ### 修改：全都对齐到 H3,W3
            ir_aligned.append(self._align_to_hw(ir_feats[i],  (Ht, Wt)))   # ### 修改：全都对齐到 H3,W3

        rgb_stack = torch.cat([rgb_aligned_i for rgb_aligned_i in rgb_aligned], dim=1)  # ### 修改：只拼 RGB
        # if torch.isnan(rgb_stack).any():
        #     raise ValueError("rgb_stack contains NaN")

        rgb_fused = self.rgb_level_reduce(rgb_stack) 

        # if torch.isnan(rgb_fused).any():
        #     raise ValueError("rgb_fused contains NaN")

        center_points, uav_exist = None, None

        if self.use_centerPoint:
            center_points = self.centerPoint_heads(rgb_fused)  # ### 修改：输入 rgb_fused

        if self.use_exist:
            # 约定：ExistPredictor 返回 (weighted_feat, exist_score)
            uav_exist = self.uav_exist_heads(rgb_fused)  # ### 修改：输入 rgb_fused
            # uav_exist_t = uav_exist.view(uav_exist.size(0), 1, 1, 1)
            # rgb_fused = rgb_fused * uav_exist_t

        if self.use_Affine:
            ir_stack = torch.cat([ir_aligned_i for ir_aligned_i in ir_aligned], dim=1)   # ### 修改：只拼 IR
            # if torch.isnan(ir_stack).any():
            #     raise ValueError("ir_stack contains NaN")
            ir_fused = self.ir_level_reduce(ir_stack)  # [B,C,Ht,Wt]  # ### 修改：IR 融合降维
            # if torch.isnan(ir_fused).any():
            #     raise ValueError("ir_fused contains NaN")
            fused_for_affine = torch.cat([ir_fused, rgb_fused], dim=1)  # [B,2C,Ht,Wt]  # ### 修改：符合你的要求
            # fused_for_affine, _ = self.interleave_by_level(rgb_aligned, ir_aligned, order=(4,3,2,1,0))
            affine_params = self.affine_heads(fused_for_affine)            # [B,6]
            # m = affine_params.abs().max().item()
            # print("theta abs max:", m)
            txtys = affine_params[:, 4:]                                   # [B,2]
            # theta = affine_params.view(-1, 2, 3)  # [B,2,3]
            a  = affine_params[:, 0]
            b  = affine_params[:, 1]
            c  = affine_params[:, 2]
            d  = affine_params[:, 3]
            tx = affine_params[:, 4]
            ty = affine_params[:, 5]
            theta = torch.stack(
                [torch.stack([a, b, tx], dim=1),
                torch.stack([c, d, ty], dim=1)],
                dim=1
            )  # [B,2,3]

            # B,C,H,W = weighted_rgb.shape
            # grid = F.affine_grid(theta, size=[B, C, H, W], align_corners=True)
            # warped_rgb = F.grid_sample(weighted_rgb, grid, align_corners=True, mode='bilinear')

            # if self.use_localOffset:
            #     # refine_fused = torch.cat([ir_fused, warped_rgb], dim=1)  
            #     refine_fused, _ = self.interleave_by_level(rgb_aligned, ir_aligned, order=(4,3,2,1,0))
            #     warped_rgb = self.offset_heads(refine_fused, warped_rgb)

            # ch_list = [256,128,64,32,16]
            # warped_rgb_feats = self.split_by_channels(warped_rgb, ch_list, order=(4,3,2,1,0))
            warped_rgb_feats = []
            for i in range(num_features):
                feat_i = rgb_feats[i]  # 保持原尺度,没经过weight_map
                Bi, Ci, Hi, Wi = feat_i.shape

                # ### 关键：θ 相同，但每层分辨率不同，必须按各自 size 生成 grid
                grid_i = F.affine_grid(theta, size=[Bi, Ci, Hi, Wi], align_corners=False)
                # warped_i = F.grid_sample(feat_i, grid_i, align_corners=False, mode='bilinear')

                # self._check("affine_params", affine_params)
                # self._check("theta", theta)
                # self._check("grid_i", grid_i)
                # self._check("warped_i", warped_i)

                if self.use_localOffset: #整图漂移
                    warped_affine = F.grid_sample(feat_i, grid_i, align_corners=False, mode='bilinear')  # 用于预测offset
                    refine_fused = torch.cat([ir_feats[i], warped_affine], dim=1) 
                    # warped_i = self.offset_heads[i](refine_fused, warped_i)
                    offsets = self.offset_heads[i](refine_fused)
                    offset_norm = offsets.permute(0, 2, 3, 1)* 2.0   # 归一化到[-1,1]  # [B, H, W, 2]
                    final_grid = grid_i + offset_norm
                    warped_i = F.grid_sample(feat_i, final_grid, align_corners=False, mode='bilinear')
                else:
                    warped_i = F.grid_sample(feat_i, grid_i, align_corners=False, mode='bilinear')
                if self.use_exist:
                    uav_exist_i = uav_exist.view(uav_exist.size(0), 1, 1, 1)
                    warped_i = warped_i * uav_exist_i
                if self.use_weight_map:
                    weight_map = self.weight_heads[i](warped_i)          #预测权重图，是否存在无人机
                    warped_i = warped_i * weight_map           # ### 修改：对融合RGB进行像素抑制  
                warped_rgb_feats.append(warped_i)
        
        # # ============================================================
        # # 6) Stage B：局部偏移（仅预测一次 offset/mask），然后对 5 层 RGB 复用
        # #    用 (ir_fused + 第3层仿射后RGB) 进行 refine（同样满足“与5层IR融合cat后续操作”的精神）
        # # ============================================================
        # if self.use_localOffset:
        #     warped_rgb_l3 = warped_rgb_feats[l3]  # 第3层尺度
        #     # ### 修改：refine 输入使用 5层IR融合特征 ir_fused（在第3层尺度）+ 第3层 warped_rgb
        #     refine_fused = torch.cat([ir_fused, self._align_to_hw(warped_rgb_l3, (Ht, Wt))], dim=1)  # [B,2C,Ht,Wt]

        #     # ### 修改：仅预测一次 offset/mask（base=第3层尺度）
        #     offset_base, mask_base = self.offset_heads.predict(refine_fused)

        #     # ### 修改：对 5 层统一 apply（内部自动 resize+scale dx/dy）
        #     for i in range(5):
        #         warped_rgb_feats[i] = self.offset_heads.apply(warped_rgb_feats[i], offset_base, mask_base)

        # return warped_rgb_feats, center_points, uav_exist, txtys
        return warped_rgb_feats, center_points, uav_exist, affine_params


    def _check(self, name, t):
        if not torch.isfinite(t).all():
            raise RuntimeError(f"[Non-finite] {name}")
    
    def _align_to_hw(self, feat, target_hw):
        Ht, Wt = target_hw
        H, W = feat.shape[-2:]

        # ### 修改行：下采样到 target_hw（pool2d 语义）
        if (H > Ht) or (W > Wt):
            return F.adaptive_avg_pool2d(feat, output_size=(Ht, Wt))


        # ### 修改行：上采样到 target_hw
        if (H < Ht) or (W < Wt):
            return F.interpolate(feat, size=(Ht, Wt), mode="bilinear", align_corners=False)

        return feat

    def interleave_by_level(self, rgb_aligned, ir_aligned, order=(4, 3, 2, 1, 0)):
        feats = []
        rgb_splits = []
        for i in order:
            # ### 修改行：按层整块交错，而非逐通道交错
            feats.append(rgb_aligned[i])                 # [B, Ci, H, W]
            feats.append(ir_aligned[i])                  # [B, Ci, H, W]
            rgb_splits.append(rgb_aligned[i].shape[1])   # 记录该层 RGB 的通道数 Ci
        fused = torch.cat(feats, dim=1)
        return fused, rgb_splits

    def split_by_channels(self, packed: torch.Tensor, ch_list, order=(4, 3, 2, 1, 0)):
        out = [None] * 5
        idx = 0
        for i in order:
            ci = ch_list[i]
            out[i] = packed[:, idx: idx + ci, :, :]
            idx += ci
        return out

class RGBAdjusterSingleLevel(nn.Module):
    def __init__(
        self,
        in_ch=64,
        use_exist=False,
        use_localOffset=False,
        use_weight_map=False,
        enable_grad_loss=False,      
        enable_contrast_loss=False,  
        weight_grad=1.0,
        weight_contrast=1,
        align_weight=0.1,           # 总损失缩放因子
        contrast_temp=0.1,
    ):
        super().__init__()
        
        self.use_exist = use_exist
        self.use_weight_map = use_weight_map
        self.use_localOffset = use_localOffset
        self.in_ch = in_ch
        self.enable_grad_loss=enable_grad_loss
        self.enable_contrast_loss=enable_contrast_loss
        self.weight_grad=weight_grad
        self.weight_contrast=weight_contrast
        self.align_weight=align_weight
        self.contrast_temp = contrast_temp

        # === Affine 是强制的 ===
        self.affine_head = AffinePredictor(in_ch=in_ch,scale=1)

        if self.use_exist:
            self.exist_head = ExistPredictor(in_ch)

        if self.use_weight_map:
            self.weight_head = nn.Sequential(
                Conv(in_ch, in_ch//4, k=3, p=1, act=True),
                Conv(in_ch//4, in_ch, k=3, p=1, act=True),              # <<< 新增：增强非线性
                Conv(in_ch, in_ch//8, k=3, p=1, act=True),               # <<< 新增：再提一层特征
                Conv(in_ch//8, 1, k=1, p=0, act=True),  
                nn.Sigmoid()
            )

        if self.use_localOffset:
            self.offset_head = LocalOffsetPredictor(in_ch * 2)

        # 固定 Sobel 算子
        self.gradient_conv_x = nn.Conv2d(1, 1, 3, padding=1, bias=False)
        self.gradient_conv_x.weight.data = torch.tensor([[[[-1, 0, 1],
                                                           [-2, 0, 2],
                                                           [-1, 0, 1]]]], dtype=torch.float32)
        self.gradient_conv_x.requires_grad_(False)
        
        self.gradient_conv_y = nn.Conv2d(1, 1, 3, padding=1, bias=False)
        self.gradient_conv_y.weight.data = torch.tensor([[[[-1, -2, -1],
                                                           [0, 0, 0],
                                                           [1, 2, 1]]]], dtype=torch.float32)
        self.gradient_conv_y.requires_grad_(False)

    def compute_gradients(self, heatmap):
        grad_x = self.gradient_conv_x(heatmap)
        grad_y = self.gradient_conv_y(heatmap)
        grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
        return grad_x, grad_y, grad_mag

    def _contrastive_align_loss(self, feat_ref, feat_aligned, mask):
        """
        feat_ref:     (B,C,H,W) 作为“参考”（例如 IR）
        feat_aligned: (B,C,H,W) 作为“被对齐”（例如 warped RGB）
        mask:         (B,1,H,W) 有效区域（0/1 或 0~1）
        """
        B, C, H, W = feat_ref.shape
        feat_ref = F.normalize(feat_ref, dim=1)
        feat_aligned = F.normalize(feat_aligned, dim=1)

        # 3x3 邻域偏移（中心在第0个，便于 label=0）
        # -------------------- # 修改点：固定 3x3 邻域 --------------------
        offsets = [(0, 0),
                   (-1, -1), (-1, 0), (-1, 1),
                   (0, -1),          (0, 1),
                   (1, -1),  (1, 0),  (1, 1)]
        # -------------------------------------------------------------

        total_loss = 0.0
        valid_img = 0

        for b in range(B):
            m = mask[b, 0]  # (H,W)
            pos = torch.nonzero(m > 0, as_tuple=False)  # (N,2) -> (y,x)
            if pos.numel() == 0:
                continue

            # -------------------- # 修改点：可选下采样，防止点数过多 --------------------
            # 原因：有时 mask 很大；即便 3x3 也会让总计算偏大
            # 作用：固定最多取 1024 个点，训练更稳（不影响核心逻辑）
            if pos.size(0) > 1024:
                idx = torch.randperm(pos.size(0), device=pos.device)[:1024]
                pos = pos[idx]
            # ---------------------------------------------------------------------

            yy = pos[:, 0]
            xx = pos[:, 1]

            # 取 ref 中这些点的向量：q (N,C)
            q = feat_ref[b, :, yy, xx].t().contiguous()

            # 为每个点构造 3x3 候选：k (N,9,C)
            k_list = []
            for dy, dx in offsets:
                y2 = (yy + dy).clamp(0, H - 1)
                x2 = (xx + dx).clamp(0, W - 1)
                k = feat_aligned[b, :, y2, x2].t().contiguous()  # (N,C)
                k_list.append(k)
            k9 = torch.stack(k_list, dim=1)  # (N,9,C)

            # logits: (N,9) = q·k
            logits = torch.einsum("nc,nkc->nk", q, k9) / self.contrast_temp

            # label 永远是 0（因为 offsets[0]=(0,0) 为中心）
            labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)

            # CE：让中心相似度最大
            loss1 = F.cross_entropy(logits, labels)

            # -------------------- # 修改点：加一个对称项（可选但建议保留） --------------------
            # 作用：同时约束 “ref->aligned” 与 “aligned->ref”，让对齐更稳
            # 对称项中，把 feat_aligned 的中心向量当 q2，把 feat_ref 的 3x3 当候选
            q2 = feat_aligned[b, :, yy, xx].t().contiguous()  # (N,C)
            k2_list = []
            for dy, dx in offsets:
                y2 = (yy + dy).clamp(0, H - 1)
                x2 = (xx + dx).clamp(0, W - 1)
                k2 = feat_ref[b, :, y2, x2].t().contiguous()
                k2_list.append(k2)
            k2_9 = torch.stack(k2_list, dim=1)  # (N,9,C)
            logits2 = torch.einsum("nc,nkc->nk", q2, k2_9) / self.contrast_temp
            loss2 = F.cross_entropy(logits2, labels)
            # ---------------------------------------------------------------------

            total_loss += 0.5 * (loss1 + loss2)
            valid_img += 1

        return total_loss / max(valid_img, 1)


    def forward(self, x):
        rgb_feat, ir_feat=x[0],x[1]
        B, C, H, W = rgb_feat.shape

        # === 辅助预测（基于原始 RGB 特征）===
        uav_exist = self.exist_head(rgb_feat) if self.use_exist else None

        # === 1. 强制进行仿射对齐 ===
        # fused_for_affine = torch.cat([ir_feat,rgb_feat], dim=1)  # [B, 2C, H, W]

        # affine_params = self.affine_head(fused_for_affine.detach())        # [B, 6]
         # === 4. 权重图抑制（可选）===
        if self.use_weight_map:
            weight_map = self.weight_head(rgb_feat.detach())
            weight_map_ir = self.weight_head(ir_feat.detach())
            rgb_feat = rgb_feat * weight_map
            ir_feat = ir_feat * weight_map
        
        affine_params = self.affine_head(rgb_feat, ir_feat) 

        a, b, c, d = affine_params[:, 0], affine_params[:, 1], affine_params[:, 2], affine_params[:, 3]
        tx, ty = affine_params[:, 4], affine_params[:, 5]
        theta = torch.stack([
            torch.stack([a, b, tx], dim=1),
            torch.stack([c, d, ty], dim=1)
        ], dim=1)  # [B, 2, 3]

        grid = F.affine_grid(theta, size=(B, C, H, W), align_corners=False)
        warped_rgb = F.grid_sample(rgb_feat, grid, align_corners=False, mode='bilinear', padding_mode='border')

        # ===== 2. 自监督损失 =====
        align_loss = None
        if self.training:
            ir_heat = torch.mean(ir_feat, dim=1, keepdim=True)
            rgb_heat_aligned = torch.mean(warped_rgb, dim=1, keepdim=True)
            # ir_mask = (ir_heat > torch.mean(ir_heat)) * 1.0
            # rgb_mask = (rgb_heat_aligned > torch.mean(rgb_heat_aligned)) * 1.0
            # target_mask = torch.max(ir_mask, rgb_mask)

            total_loss = 0.0
            loss_count = 0

            # ---- 梯度一致性损失 ----
            if self.enable_grad_loss:
                ir_grad_x, ir_grad_y, ir_grad_mag = self.compute_gradients(ir_heat)
                rgb_grad_x, rgb_grad_y, rgb_grad_mag = self.compute_gradients(rgb_heat_aligned)
                # grad_loss_x = F.mse_loss(ir_grad_x * target_mask, rgb_grad_x * target_mask)
                # grad_loss_y = F.mse_loss(ir_grad_y * target_mask, rgb_grad_y * target_mask)
                # grad_loss_mag = F.mse_loss(ir_grad_mag * target_mask, rgb_grad_mag * target_mask)
                grad_loss_x = F.mse_loss(ir_grad_x , rgb_grad_x )
                grad_loss_y = F.mse_loss(ir_grad_y , rgb_grad_y )
                grad_loss_mag = F.mse_loss(ir_grad_mag , rgb_grad_mag )
                grad_loss = 0.4 * grad_loss_x + 0.4 * grad_loss_y + 0.2 * grad_loss_mag
                total_loss += self.weight_grad * grad_loss
                loss_count += 1

            # ---- 对比对齐损失 ----
            if self.enable_contrast_loss:
                # contrastive_loss = self._contrastive_align_loss(ir_feat, warped_rgb, target_mask)
                contrastive_loss = self._contrastive_align_loss(ir_feat, warped_rgb)
                total_loss += self.weight_contrast * contrastive_loss
                loss_count += 1

            # 若所有损失都关闭，则总损失为0
            align_loss = self.align_weight * (total_loss / max(loss_count, 1)) if loss_count > 0 else None

        final_grid = grid
        # === 2. 局部偏移（ =可选）===
        if self.use_localOffset:
            refine_input = torch.cat([warped_rgb, ir_feat], dim=1)  # [B, 2C, H, W]
            offsets = self.offset_head(refine_input.detach())                # [B, 2, H, W]
            offset_in_grid = offsets.permute(0, 2, 3, 1)       # 转为 grid 坐标系
            final_grid = grid + offset_in_grid
            warped_rgb = F.grid_sample(rgb_feat, final_grid, align_corners=False, mode='bilinear', padding_mode='border')

        # # === 3. 存在性门控（可选）===
        # if self.use_exist:
        #     warped_rgb = warped_rgb * uav_exist.view(B, 1, 1, 1)        

        # ri = torch.cat([rgb_feat, ir_feat], dim=1)  # [B, 2C, H, W]
        # offsets = self.offset_head(ri.detach())                # [B, 2, H, W]
        # offset_in_grid = offsets.permute(0, 2, 3, 1)       # 转为 grid 坐标系
        # final_grid = offset_in_grid
        # warped_rgb = F.grid_sample(rgb_feat, final_grid, align_corners=False, mode='bilinear', padding_mode='border')

        # return warped_rgb, align_loss, affine_params
        return warped_rgb, final_grid, None


# ========== 仿射矩阵复合工具函数 ==========
def affine_2x3_to_3x3(affine_2x3):
    if affine_2x3.ndim == 2:
        affine_mat = affine_2x3.view(-1, 2, 3)
    else:
        affine_mat = affine_2x3
    B = affine_mat.shape[0]
    device = affine_mat.device
    dtype = affine_mat.dtype
    row_2 = torch.tensor([[[0.0, 0.0, 1.0]]], device=device, dtype=dtype).repeat(B, 1, 1)
    affine_3x3 = torch.cat([affine_mat, row_2], dim=1)
    return affine_3x3

def affine_3x3_to_2x3(affine_3x3):
    affine_2x3_mat = affine_3x3[:, :2, :]
    affine_2x3_flat = affine_2x3_mat.reshape(-1, 6)
    return affine_2x3_flat

def compose_affine(affine_prev, affine_delta):
    prev_3x3 = affine_2x3_to_3x3(affine_prev)
    delta_3x3 = affine_2x3_to_3x3(affine_delta)
    final_3x3 = torch.bmm(prev_3x3, delta_3x3)
    final_2x3 = affine_3x3_to_2x3(final_3x3)
    return final_2x3

# ========== 多层级联对齐主模块 ==========
class MultiScaleCascadeAligner(nn.Module):
    def __init__(
        self,
        in_chs=[64,128,256],
        use_exist=False,
        use_localOffset=False,
        affine_scales = [1,1,1],
        offset_scales = [0.1,0.1,0.1],
        use_weight_map=False,
        enable_grad_loss=False,
        enable_contrast_loss=False,
        weight_grad=1.0,
        weight_contrast=1.0,
        align_weight=0.1,
        contrast_temp=0.1,
        levels=[40,20,10],
    ):
        super().__init__()
        self.levels = levels
        self.num_levels = len(levels)
        self.enable_grad_loss = enable_grad_loss
        self.enable_contrast_loss = enable_contrast_loss
        self.weight_grad = weight_grad
        self.weight_contrast = weight_contrast
        self.align_weight = align_weight
        self.contrast_temp = contrast_temp
        self.use_exist = use_exist
        self.use_localOffset = use_localOffset

        self.affine_predictors = nn.ModuleList(
            AffinePredictor(
                in_ch=in_chs[i],
                kernel_size=3,
                use_dropout=False,
                scale=affine_scales[i]
            )
            for i in range(len(levels))
        )

        if self.use_localOffset:
            self.offset_predictors = nn.ModuleList(
                LocalOffsetPredictor(
                    in_ch=in_chs[i]*2,
                    offset_scale=offset_scales[i],
                )
                for i in range(len(levels))
            )

    def forward(self, x):
        rgb_feat_list, ir_feat_list = x[:self.num_levels], x[self.num_levels:]
        assert len(rgb_feat_list) == len(ir_feat_list) == self.num_levels, "层级数不匹配"
        
        # 初始化返回结果
        aligned_rgb_list = []
        final_grid_list = []
        total_loss = 0.0

        # ========== Step1: 用最大尺寸层（Level0）预测σ（exist_score） ==========
        exist_score = None

        # ========== Step2: 从最后一层（低分辨率）开始级联处理 ==========
        prev_affine = None
        prev_offset = None
        prev_grid = None

        for level_idx in reversed(range(self.num_levels)):
            rgb_feat = rgb_feat_list[level_idx]
            ir_feat = ir_feat_list[level_idx]
            B, C, H, W = rgb_feat.shape
            mask = torch.ones((B,1,H,W), device=rgb_feat.device)
            curr_offset = None

            # 1. 最后一层：预测基础仿射+偏移
            if level_idx == self.num_levels - 1:
                base_affine = self.affine_predictors[level_idx](rgb_feat, ir_feat)  # [B,6]
                curr_affine = base_affine
                # 生成基础grid
                a, b, c, d = base_affine[:, 0], base_affine[:, 1], base_affine[:, 2], base_affine[:, 3]
                tx, ty = base_affine[:, 4], base_affine[:, 5]
                affine_mat = torch.stack([
                    torch.stack([a, b, tx], dim=1),
                    torch.stack([c, d, ty], dim=1)
                ], dim=1)  # [B, 2, 3]

                curr_grid = F.affine_grid(affine_mat, size=(B, C, H, W), align_corners=False)
                rgb_affined = F.grid_sample(
                    rgb_feat, curr_grid,
                    align_corners=False, mode='bilinear', padding_mode='border'
                )

                if self.use_localOffset:
                    # curr_grid_reshaped = curr_grid.permute(0, 3, 1, 2)
                    base_offset_feat = torch.cat([rgb_affined, ir_feat], dim=1)
                    base_offset = self.offset_predictors[level_idx](base_offset_feat)  # [B,2,H,W]
                    curr_offset = base_offset
                    curr_grid = curr_grid + base_offset.permute(0,2,3,1)
                
            # 2. 前几层：继承上一层结果 + 预测增量修正
            else:
                # 2.1 上采样上一层的grid到本层分辨率
                prev_grid_up = F.interpolate(
                    prev_grid.permute(0,3,1,2),  # [B,2,H_prev,W_prev]
                    size=(H,W),
                    mode='bilinear',
                    align_corners=False
                ).permute(0,2,3,1)  # [B,H,W,2]

                # 2.2 用上采样的grid wrap本层RGB
                rgb_warped = F.grid_sample(
                    rgb_feat, prev_grid_up,
                    align_corners=False, mode='bilinear', padding_mode='border'
                )

                # 2.3 预测增量仿射矩阵
                delta_affine = self.affine_predictors[level_idx](rgb_warped, ir_feat) 
                curr_affine = compose_affine(prev_affine, delta_affine)
                a, b, c, d = curr_affine[:, 0], curr_affine[:, 1], curr_affine[:, 2], curr_affine[:, 3]
                tx, ty = curr_affine[:, 4], curr_affine[:, 5]
                affine_mat = torch.stack([
                    torch.stack([a, b, tx], dim=1),
                    torch.stack([c, d, ty], dim=1)
                ], dim=1)  # [B, 2, 3]
                curr_grid = F.affine_grid(affine_mat, size=(B, C, H, W), align_corners=False)
                rgb_affined = F.grid_sample(
                    rgb_warped, curr_grid,
                    align_corners=False, mode='bilinear', padding_mode='border'
                )


                # 2.4 预测增量偏移
                if self.use_localOffset:
                    # curr_grid_reshaped = curr_grid.permute(0, 3, 1, 2)
                    delta_offset_feat = torch.cat([rgb_affined, ir_feat], dim=1)
                    delta_offset = self.offset_predictors[level_idx](delta_offset_feat) 
                    prev_offset_up = F.interpolate(
                        prev_offset, size=(H,W),
                        mode='bilinear', align_corners=False
                    )
                    curr_offset = prev_offset_up + delta_offset
                    curr_grid = curr_grid + curr_offset.permute(0,2,3,1)

            # 3. 用最终grid wrap本层RGB（最终对齐结果）
            # aligned_rgb = F.grid_sample(
            #     rgb_feat, curr_grid,
            #     align_corners=False, mode='bilinear', padding_mode='border'
            # )

            # 5. 保存当前层结果（后续层继承）
            prev_affine = curr_affine
            prev_offset = curr_offset
            prev_grid = curr_grid

            final_grid_list.append(curr_grid)
        
        aligned_rgb_B3 = F.grid_sample(
                rgb_feat_list[0], curr_grid,
                align_corners=False, mode='bilinear', padding_mode='border'
            )

        grid_level_B4 = F.interpolate(
                curr_grid.permute(0,3,1,2), 
                size=(rgb_feat_list[1].shape[2], rgb_feat_list[1].shape[3]), 
                mode='bilinear', 
                align_corners=False
            ).permute(0,2,3,1)
        
        aligned_rgb_B4 = F.grid_sample(
                rgb_feat_list[1], grid_level_B4,
                align_corners=False, mode='bilinear', padding_mode='border'
            )
        
        grid_level_B5 = F.interpolate(
                curr_grid.permute(0,3,1,2), 
                size=(rgb_feat_list[2].shape[2], rgb_feat_list[2].shape[3]), 
                mode='bilinear', 
                align_corners=False
            ).permute(0,2,3,1)
        aligned_rgb_B5 = F.grid_sample(
                rgb_feat_list[2], grid_level_B5,
                align_corners=False, mode='bilinear', padding_mode='border'
            )
        
        aligned_rgb_list=[aligned_rgb_B5,aligned_rgb_B4,aligned_rgb_B3]
        # 反转结果列表 → 高→低分辨率
        aligned_rgb_list = aligned_rgb_list[::-1]
        final_grid_list = final_grid_list[::-1]

        # print("aligned_rgb_list[0].shape:",aligned_rgb_list[0].shape)
        # print("aligned_rgb_list[1].shape:",aligned_rgb_list[1].shape)
        # print("aligned_rgb_list[2].shape:",aligned_rgb_list[2].shape)

        return aligned_rgb_list[0],aligned_rgb_list[1],aligned_rgb_list[2],final_grid_list[0], final_grid_list[1],final_grid_list[2], exist_score
        # return aligned_rgb_list[0],final_grid_list[0], exist_score


    """
    def forward(self, x):
        rgb_feat_list, ir_feat_list = x[:self.num_levels], x[self.num_levels:]
        assert len(rgb_feat_list) == len(ir_feat_list) == self.num_levels, "层级数不匹配"
        
        # 初始化返回结果
        aligned_rgb_list = []
        final_affine_list = []
        final_grid_list = []
        total_loss = 0.0

        # ========== Step1: 用最大尺寸层（Level0）预测σ（exist_score） ==========
        exist_score = None

        # ========== Step2: 从最后一层（低分辨率）开始级联处理 ==========
        prev_offset = None
        prev_grid = None

        for level_idx in reversed(range(self.num_levels)):
            rgb_feat = rgb_feat_list[level_idx]
            ir_feat = ir_feat_list[level_idx]
            B, C, H, W = rgb_feat.shape
            mask = torch.ones((B,1,H,W), device=rgb_feat.device)
            curr_offset = None

            # 1. 最后一层：预测基础仿射+偏移
            if level_idx == self.num_levels - 1:
                if self.use_localOffset:
                    # curr_grid_reshaped = curr_grid.permute(0, 3, 1, 2)
                    base_offset_feat = torch.cat([rgb_feat, ir_feat], dim=1)
                    base_offset = self.offset_predictors[level_idx](base_offset_feat)  # [B,2,H,W]
                    curr_offset = base_offset
                    curr_grid = base_offset.permute(0,2,3,1)
                
            # 2. 前几层：继承上一层结果 + 预测增量修正
            else:
                # 2.1 上采样上一层的grid到本层分辨率
                prev_grid_up = F.interpolate(
                    prev_grid.permute(0,3,1,2),  # [B,2,H_prev,W_prev]
                    size=(H,W),
                    mode='bilinear',
                    align_corners=False
                ).permute(0,2,3,1)  # [B,H,W,2]

                # 2.2 用上采样的grid wrap本层RGB
                rgb_warped = F.grid_sample(
                    rgb_feat, prev_grid_up,
                    align_corners=False, mode='bilinear', padding_mode='border'
                )

                # 2.4 预测增量偏移
                if self.use_localOffset:
                    # curr_grid_reshaped = curr_grid.permute(0, 3, 1, 2)
                    delta_offset_feat = torch.cat([rgb_warped, ir_feat], dim=1)
                    delta_offset = self.offset_predictors[level_idx](delta_offset_feat) 
                    prev_offset_up = F.interpolate(
                        prev_offset, size=(H,W),
                        mode='bilinear', align_corners=False
                    )
                    curr_offset = prev_offset_up + delta_offset
                    curr_grid = curr_offset.permute(0,2,3,1)

            # 3. 用最终grid wrap本层RGB（最终对齐结果）
            aligned_rgb = F.grid_sample(
                rgb_feat, curr_grid,
                align_corners=False, mode='bilinear', padding_mode='border'
            )
            # 5. 保存当前层结果（后续层继承）
            prev_offset = curr_offset
            prev_grid = curr_grid

            # 6. 收集返回结果（先按低→高，最后反转）
            aligned_rgb_list.append(aligned_rgb)
            final_grid_list.append(curr_grid)

        # 反转结果列表 → 高→低分辨率
        aligned_rgb_list = aligned_rgb_list[::-1]
        final_grid_list = final_grid_list[::-1]

        # print("aligned_rgb_list[0].shape:",aligned_rgb_list[0].shape)
        # print("aligned_rgb_list[1].shape:",aligned_rgb_list[1].shape)
        # print("aligned_rgb_list[2].shape:",aligned_rgb_list[2].shape)
        # print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
        return aligned_rgb_list[0],aligned_rgb_list[1],aligned_rgb_list[2],final_grid_list[0], final_grid_list[1],final_grid_list[2], exist_score
        # return aligned_rgb_list[0],final_grid_list[0], exist_score
    """