import torch
import torch.nn as nn
import torch.nn.functional as F
from .conv import Conv

#傅里叶变换
class FourierUnit(nn.Module):

    def __init__(self, in_channels, out_channels, groups=1):
        super(FourierUnit, self).__init__()
        self.groups = groups
        self.conv_layer = torch.nn.Conv2d(in_channels=in_channels * 2, out_channels=out_channels * 2,
                                          kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False)
        self.bn = torch.nn.BatchNorm2d(out_channels * 2)
        self.relu = torch.nn.ReLU(inplace=True)

    def forward(self, x):
        batch, c, h, w = x.size()

        # (batch, c, h, w/2+1, 2)
        ffted = torch.fft.rfft2(x, norm='ortho')
        x_fft_real = torch.unsqueeze(torch.real(ffted), dim=-1)
        x_fft_imag = torch.unsqueeze(torch.imag(ffted), dim=-1)
        ffted = torch.cat((x_fft_real, x_fft_imag), dim=-1)
        # (batch, c, 2, h, w/2+1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view((batch, -1,) + ffted.size()[3:])

        ffted = self.conv_layer(ffted)  # (batch, c*2, h, w/2+1)
        ffted = self.relu(self.bn(ffted))
        

        ffted = ffted.view((batch, -1, 2,) + ffted.size()[2:]).permute(
            0, 1, 3, 4, 2).contiguous()  # (batch,c, t, h, w/2+1, 2)
        ffted = torch.view_as_complex(ffted)

        output = torch.fft.irfft2(ffted, s=(h, w), norm='ortho')

        return output

class SpatialMask(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 5, 7), "kernel_size建议用3/5/7"
        padding = kernel_size // 2

        # 关键：通道聚合（avg+max）后用一个卷积预测空间mask
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        # 初始化：让初始mask接近0.5，避免一开始就全抑制/全放开（更稳）
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        # x: [B,C,H,W]
        avg_map = torch.mean(x, dim=1, keepdim=True)          # [B,1,H,W]
        max_map, _ = torch.max(x, dim=1, keepdim=True)        # [B,1,H,W]
        attn_in = torch.cat([avg_map, max_map], dim=1)        # [B,2,H,W]

        mask = torch.sigmoid(self.conv(attn_in))              # [B,1,H,W] in [0,1]
        x_out = x * mask

        return x_out

class ExistMask(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.l = nn.Linear(channel*2, 1)

    def forward(self, x):
        # x: [B,C,H,W]
        avg_map =  self.gap(x)      
        max_map =  self.gmp(x)        
        attn_in = torch.cat([avg_map, max_map], dim=1).flatten(1)
        delta = torch.sigmoid(self.l(attn_in))           

        return delta.view(-1, 1, 1, 1)

    
class AdaptiveEnhance(nn.Module):
    """
    批处理优化版本
    避免使用索引操作，提高GPU并行效率
    """
    
    def __init__(self, channels, threshold=0.25):
        super().__init__()
        self.channels = channels
        self.threshold = threshold
        
        # RGB存在性判断
        self.inra_rgb = ExistMask(channels)
        
        # 融合模块
        self.fuse_rgb = CGAFusion(channels)
        self.fuse_ir = CGAFusion(channels)
    
    def forward(self, x_rgb, x_ir):
        B, C, H, W = x_rgb.shape
        
        # 1. 计算RGB存在概率
        d_rgb = self.inra_rgb(x_rgb)  # [B, 1, 1, 1]
        
        # 2. 创建权重掩码
        low_conf_weight = (d_rgb < self.threshold).float()  # 低置信度权重
        high_conf_weight = 1.0 - low_conf_weight            # 高置信度权重
        
        # 3. 计算低置信度分支（直接替换）
        rgb_low = x_ir  # 低置信度时直接用IR替换RGB
        ir_low = x_ir   # IR保持不变
        
        # 4. 计算高置信度分支（深度融合）
        # 计算差异
        diff = x_rgb - x_ir
        
        # 深度融合
        rgb_high = self.fuse_rgb(diff, x_rgb)
        ir_high = self.fuse_ir(diff, x_ir)
        
        # 5. 扩展权重到特征图维度
        low_conf_weight_expanded = low_conf_weight.expand_as(x_rgb)
        high_conf_weight_expanded = high_conf_weight.expand_as(x_rgb)
        
        # 6. 加权融合两个分支。低置信度分支直接替换为x_ir
        rgb_out = low_conf_weight_expanded * rgb_low + high_conf_weight_expanded * rgb_high
        ir_out = low_conf_weight_expanded * ir_low + high_conf_weight_expanded * ir_high
        
        # 7. 统计信息
        stats = {
            'low_conf_ratio': low_conf_weight.mean().item(),
            'high_conf_ratio': high_conf_weight.mean().item(),
            'avg_confidence': d_rgb.mean().item()
        }
        
        return rgb_out, ir_out

import torch
from torch import nn
from einops.layers.torch import Rearrange


class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.sa = nn.Conv2d(2, 1, 7, padding=3, padding_mode='reflect' ,bias=True)

    def forward(self, x):
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_max, _ = torch.max(x, dim=1, keepdim=True)
        x2 = torch.concat([x_avg, x_max], dim=1)
        sattn = self.sa(x2)
        return sattn


class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction = 8):
        super(ChannelAttention, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.ca = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, padding=0, bias=True),
        )

    def forward(self, x):
        x_gap = self.gap(x)
        cattn = self.ca(x_gap)
        return cattn

    
class PixelAttention(nn.Module):
    def __init__(self, dim):
        super(PixelAttention, self).__init__()
        self.pa2 = nn.Conv2d(2 * dim, dim, 7, padding=3, padding_mode='reflect' ,groups=dim, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, pattn1):
        B, C, H, W = x.shape
        x = x.unsqueeze(dim=2) # B, C, 1, H, W
        pattn1 = pattn1.unsqueeze(dim=2) # B, C, 1, H, W
        x2 = torch.cat([x, pattn1], dim=2) # B, C, 2, H, W
        x2 = Rearrange('b c t h w -> b (c t) h w')(x2)
        pattn2 = self.pa2(x2)
        pattn2 = self.sigmoid(pattn2)
        return pattn2


class CGAFusion(nn.Module):
    def __init__(self, dim, reduction=8):
        super(CGAFusion, self).__init__()
        self.sa = SpatialAttention()
        self.ca = ChannelAttention(dim, reduction)
        self.pa = PixelAttention(dim)
        self.conv = nn.Conv2d(dim, dim, 1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, diff):
        cattn = self.ca(x)
        sattn = self.sa(x)
        pattn1 = sattn + cattn
        pattn2 = self.sigmoid(self.pa(diff, pattn1))
        result = x + pattn2 * x 
        result = self.conv(result)
        return result