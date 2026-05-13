import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops.layers.torch import Rearrange
from .conv import Conv
from .block import SPPF

from einops import rearrange

class ProtoRegistrator(nn.Module):
    def __init__(self, channel, width):
        super().__init__()
        self.channel = channel
        self.width = width
        
        # 初始化 prototypes (作为prompts)
        self.prototype_x = nn.Parameter(torch.Tensor(1, channel, width, width))
        self.prototype_y = nn.Parameter(torch.Tensor(1, channel, width, width))
        nn.init.xavier_uniform_(self.prototype_x)
        nn.init.xavier_uniform_(self.prototype_y)
        
        self.attn_conv = nn.Conv2d(4, 1, 5, padding=2, padding_mode='reflect', bias=True)
        self.sigmoid = nn.Sigmoid()
        
        # 每个组处理4个通道（来自RGB、IR和两个prompts）
        self.gc = nn.Conv2d(4 * channel, channel, 5, padding=2, padding_mode='reflect', 
                           groups=channel, bias=True)
        self.offsets_c = nn.Conv2d(channel, 2, 3, padding=1, padding_mode='reflect', bias=True)
        nn.init.zeros_(self.offsets_c.weight)
        nn.init.zeros_(self.offsets_c.bias)

    def forward(self, x):
        """
        Args:
            x_rgb: [B, C, H, W]
            x_ir: [B, C, H, W]
        Returns:
            校正后的RGB图像和偏移量
        """
        x_rgb, x_ir = x[0], x[1]
        B, C, H, W = x_rgb.shape
        # print(x_rgb.shape)
        
        # 1. 计算GAP和GMP
        x_avg_rgb = torch.mean(x_rgb, dim=1, keepdim=True)
        x_max_rgb, _ = torch.max(x_rgb, dim=1, keepdim=True)
        x_avg_ir = torch.mean(x_ir, dim=1, keepdim=True)
        x_max_ir, _ = torch.max(x_ir, dim=1, keepdim=True)
        
        # 2. 生成注意力图
        x_pool = torch.cat([x_avg_rgb, x_max_rgb, x_avg_ir, x_max_ir], dim=1)
        attn = self.attn_conv(x_pool)
        attn = self.sigmoid(attn)
        
        # 3. 应用注意力到prototypes
        attn_expanded = attn.expand(-1, C, -1, -1)
        weighted_proto_x = attn_expanded * self.prototype_x.expand(B, -1, -1, -1)
        weighted_proto_y = attn_expanded * self.prototype_y.expand(B, -1, -1, -1)
        
        # 4. 拼接RGB、IR和加权的prototypes
        # 原始形状都是 [B, C, H, W]
        x_concat = torch.cat([x_rgb, x_ir, weighted_proto_x, weighted_proto_y], dim=1)  # [B, 4*C, H, W]
        
        # 5. 使用Rearrange进行通道重排，生成offsets
        # 将通道维度重新组织为4个一组
        # 从 [B, 4*C, H, W] 到 [B, C, 4, H, W] 再展平为 [B, 4*C, H, W]
        # 但这次是按照我们想要的顺序：每组包含RGB_i, IR_i, proto_x_i, proto_y_i
        x_rearranged = rearrange(x_concat, 'b (g c) h w -> b (c g) h w', g=4, c=C)
        x_gc = self.gc(x_rearranged)  # [B, C, H, W]
        offsets = self.offsets_c(x_gc)  # [B, 2, H, W]
        offsets = torch.tanh(offsets)*0.2
        
        # 6. 校正RGB图像
        # 生成采样网格
        grid_h, grid_w = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x_rgb.device),
            torch.linspace(-1, 1, W, device=x_rgb.device),
            indexing='ij'
        )
        grid = torch.stack([grid_w, grid_h], dim=-1)  # [H, W, 2]
        grid = grid.unsqueeze(0).expand(B, -1, -1, -1)  # [B, H, W, 2]
        
        # 添加偏移量
        offsets_permuted = offsets.permute(0, 2, 3, 1)  # [B, H, W, 2]
        warped_grid = grid + offsets_permuted 
        
        # 双线性采样
        x_rgb_corrected = nn.functional.grid_sample(
            x_rgb, warped_grid, 
            mode='bilinear', 
            padding_mode='border', 
            align_corners=False
        )

        return x_rgb_corrected


def make_base_grid(B, H, W, device):
    """
    生成 [-1, 1] 归一化坐标系下的 base grid
    返回形状 [B, H, W, 2]
    """
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device),
        torch.linspace(-1, 1, W, device=device),
        indexing='ij'
    )
    grid = torch.stack([grid_x, grid_y], dim=-1)   # [H, W, 2]
    grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)
    return grid

class ResidualOffsetPredictorWithSPPF(nn.Module):
    """集成SPPF的残差偏移量预测器"""
    def __init__(self, in_channels=256, hidden_channels=128, layer=5):
        super().__init__()
        
        # 输入处理
        self.input_conv = Conv(in_channels*2, hidden_channels, 1)
        
        # SPPF模块（多尺度特征提取）
        # if layer!=5:
        #     self.sppf = SPPF(hidden_channels,hidden_channels,k=3)
        # else:
        #     self.sppf = Conv(hidden_channels, hidden_channels, 1)
        self.sppf = Conv(hidden_channels, hidden_channels, 7, 3)
        # 特征细化
        self.refine_conv = nn.Sequential(
            Conv(hidden_channels, hidden_channels//2, 3, p=1),
            Conv(hidden_channels//2, hidden_channels//4, 3, p=1),
        )
        
        # 输出层
        self.conv_out = nn.Conv2d(hidden_channels//4, 2, 3, padding=1)
        
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)
        
    def forward(self, rgb_feat, ir_feat):
        x = torch.cat([rgb_feat, ir_feat], dim=1)
        x = self.input_conv(x)
        x = self.sppf(x)
        x = self.refine_conv(x)
        offset = self.conv_out(x)
        
        return offset
  

#五层版
class CascadedProtoRegistration(nn.Module):
    def __init__(self, channels, layer_num, Conv, SPPF):
        super().__init__()
        self.layer_num = layer_num

        self.pred_0 = ResidualOffsetPredictorWithSPPF(channels[0], channels[0] // 2, 5, Conv, SPPF)
        self.pred_1 = ResidualOffsetPredictorWithSPPF(channels[1], channels[1] // 2, 4, Conv, SPPF)
        self.pred_2 = ResidualOffsetPredictorWithSPPF(channels[2], channels[2] // 2, 3, Conv, SPPF)
        self.pred_3 = ResidualOffsetPredictorWithSPPF(channels[3], channels[3] // 2, 2, Conv, SPPF)
        self.pred_4 = ResidualOffsetPredictorWithSPPF(channels[4], channels[4] // 2, 1, Conv, SPPF)

        self.align_corners = False
        self.padding_mode = "border"

        # ===== 修改点 ②：normalized offset 必须粗->细递减，防越界/乱跳 =====
        self.scales = [0.20, 0.10, 0.05, 0.03, 0.02]
        # ================================================================

    def _warp(self, x, grid_warp):
        return F.grid_sample(
            x, grid_warp,
            mode="bilinear",
            padding_mode=self.padding_mode,
            align_corners=self.align_corners
        )

    def forward(self, x):
        feats_rgb, feats_ir = x[:self.layer_num], x[self.layer_num:]

        # ===== 修改点 ③：输出 aux 给 loss 用（不再猜内部变量）=====
        aux = {"rgb_warp": [], "ir": [], "offset_total": [], "grid_warp": []}
        # ===========================================================

        # ---------- level 0 ----------
        x0_rgb, x0_ir = feats_rgb[0], feats_ir[0]
        B, _, H0, W0 = x0_rgb.shape
        grid0 = make_base_grid(B, H0, W0, x0_rgb.device, x0_rgb.dtype, self.align_corners)

        delta0 = torch.tanh(self.pred_0(x0_rgb, x0_ir)) * self.scales[0]
        grid0_warp = grid0 + delta0.permute(0, 2, 3, 1)
        x0_rgb_warp = self._warp(x0_rgb, grid0_warp)
        offset_total = delta0

        aux["rgb_warp"].append(x0_rgb_warp); aux["ir"].append(x0_ir)
        aux["offset_total"].append(offset_total); aux["grid_warp"].append(grid0_warp)

        # ---------- level 1~4 ----------
        preds = [self.pred_1, self.pred_2, self.pred_3, self.pred_4]
        for i in range(1, 5):
            xi_rgb, xi_ir = feats_rgb[i], feats_ir[i]
            B, _, Hi, Wi = xi_rgb.shape
            gridi = make_base_grid(B, Hi, Wi, xi_rgb.device, xi_rgb.dtype, self.align_corners)

            offset_up = F.interpolate(offset_total, size=(Hi, Wi), mode="bilinear", align_corners=self.align_corners)
            gridi_init = gridi + offset_up.permute(0, 2, 3, 1)
            xi_rgb_init = self._warp(xi_rgb, gridi_init)

            deltai = torch.tanh(preds[i-1](xi_rgb_init, xi_ir)) * self.scales[i]
            offset_total = offset_up + deltai

            gridi_warp = gridi + offset_total.permute(0, 2, 3, 1)
            xi_rgb_warp = self._warp(xi_rgb, gridi_warp)

            aux["rgb_warp"].append(xi_rgb_warp); aux["ir"].append(xi_ir)
            aux["offset_total"].append(offset_total); aux["grid_warp"].append(gridi_warp)

        # 输出和你原来一致：细->粗的 rgb_warp，同时带 aux
        x4_rgb_final = aux["rgb_warp"][4]
        x3_rgb_warp  = aux["rgb_warp"][3]
        x2_rgb_warp  = aux["rgb_warp"][2]
        x1_rgb_warp  = aux["rgb_warp"][1]
        x0_rgb_warp  = aux["rgb_warp"][0]
        return x4_rgb_final, x3_rgb_warp, x2_rgb_warp, x1_rgb_warp, x0_rgb_warp, aux


"""
class Offset_Generator(nn.Module):
    #multiscale dilated offset#
    def __init__(self, in_channels=256):
        super(Offset_Generator, self).__init__()

        self.branch1 = nn.Conv2d(in_channels=in_channels, out_channels=in_channels//2, kernel_size=3, dilation=1, padding=1)
        self.branch2 = nn.Conv2d(in_channels=in_channels, out_channels=in_channels//2, kernel_size=3, dilation=2, padding=2)


        self.combine = nn.Sequential(
                        nn.Conv2d(in_channels, in_channels//2, kernel_size=1, bias=False),
                        nn.BatchNorm2d(in_channels//2),
                        nn.GELU(),
                        nn.Conv2d(in_channels//2, 2 * 32, kernel_size=3, padding=1, bias=False),
                        )
        
        self.apply(self.init_conv_kaiming)
        
    def init_conv_kaiming(self,module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, a=1)

            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)


        x = torch.cat((x1, x2), dim=1)
        out = self.combine(x)

        return out

class Dual_Alignment_Module(nn.Module):
    def __init__(self, in_channels=256):
        super(Dual_Alignment_Module, self).__init__()
        
        self.in_channels = in_channels

        #spatial group alignment  32 groups
        self.delta_gen_rgb = Offset_Generator(in_channels=in_channels*2)
        self.delta_gen_ir = Offset_Generator(in_channels=in_channels*2)
        
        self.conv_rgb = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
            
        self.conv_ir = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
            

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU()
        )

        #channel modulation
        self.GAP = nn.AdaptiveAvgPool2d(1)
        self.channel_mlp = nn.Sequential(
            nn.Linear(in_features=in_channels*2, out_features=in_channels, bias=True),
            nn.ReLU(),
            nn.Linear(in_features=in_channels, out_features=in_channels*2, bias=True),
            nn.Tanh()
        )
        #lyf: init
        self.apply(self.init_conv_RandomNormal)
    
    def init_conv_RandomNormal(self,module,std=0.01):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

                    
    def bilinear_interpolate_torch_gridsample(self, input, delta=0):
        n, c, h, w = input.shape
        s = 1.0
        
        norm = torch.tensor([[[[h/s, w/s]]]]).type_as(input).to(input.device)
        w_list = torch.linspace(-1.0, 1.0, h).view(-1, 1).repeat(1, w)
        h_list = torch.linspace(-1.0, 1.0, w).repeat(h, 1)
        
        grid = torch.cat((h_list.unsqueeze(2), w_list.unsqueeze(2)), 2)
        grid = grid.repeat(n, 1, 1, 1).type_as(input).to(input.device)
        grid = grid + delta.permute(0, 2, 3, 1) / norm

        output = F.grid_sample(input, grid, align_corners=True)
        
        del grid
        del norm

        return output
    
    
    def forward(self, f_rgb, f_ir):
        batch, C, H, W = f_rgb.size()

        #
        fuse_f = torch.cat((f_rgb, f_ir), dim=1)
        rgb_offset = self.delta_gen_rgb(fuse_f)
        ir_offset = self.delta_gen_ir(fuse_f)
        #
        f_rgb_chunks = list(torch.chunk(f_rgb, 32, dim=1))
        f_ir_chunks = list(torch.chunk(f_ir, 32, dim=1))
        rgb_offset_chunks = list(torch.chunk(rgb_offset, 32, dim=1))
        ir_offset_chunks = list(torch.chunk(ir_offset, 32, dim=1))

        for i in range(len(f_rgb_chunks)):
            f_rgb_chunks[i] = self.bilinear_interpolate_torch_gridsample(f_rgb_chunks[i], rgb_offset_chunks[i])
            f_ir_chunks[i] =  self.bilinear_interpolate_torch_gridsample(f_ir_chunks[i], ir_offset_chunks[i])


        f_rgb = torch.cat(f_rgb_chunks, dim=1)
        f_ir = torch.cat(f_ir_chunks, dim=1)
        
        f_rgb = self.conv_rgb(f_rgb)
        f_ir = self.conv_ir(f_ir)
        
        #channel modulation
        rgb_channel_weights = self.GAP(f_rgb)
        ir_channel_weights = self.GAP(f_ir)
        channel_weights = self.channel_mlp(torch.cat((rgb_channel_weights, ir_channel_weights), dim=1).view(batch, 2*C).contiguous())

        channel_weights_chunks = torch.chunk(channel_weights, 2, dim=1)
        rgb_channel_weights = channel_weights_chunks[0].view(batch, C, 1, 1).contiguous()
        ir_channel_weights = channel_weights_chunks[1].view(batch, C, 1, 1).contiguous()
        f_rgb = f_rgb * (1 + rgb_channel_weights)
        f_ir  = f_ir  * (1 + ir_channel_weights)


        final_f = f_rgb + f_ir 

        final_f = self.conv(final_f)

        return final_f
    
"""





# class ResidualOffsetPredictor(nn.Module):
#     def __init__(self, channel):
#         super().__init__()

#         self.attn_conv = nn.Conv2d(4, 1, 5, padding=2, padding_mode='reflect')
#         self.sigmoid = nn.Sigmoid()

#         self.gc = nn.Conv2d(
#             4 * channel, channel,
#             5, padding=2, padding_mode='reflect',
#             groups=channel
#         )

#         self.offset_head = nn.Conv2d(channel, 2, 3, padding=1)

#         # ====== 修改点 ①：offset head 初始化为 0（残差关键） ======
#         nn.init.zeros_(self.offset_head.weight)
#         nn.init.zeros_(self.offset_head.bias)
#         # ===========================================================

#     def forward(self, x_rgb, x_ir):
#         """
#         输入必须是：已经 warp 过的 rgb + ir
#         """
#         B, C, H, W = x_rgb.shape

#         # GAP + GMP
#         rgb_avg = torch.mean(x_rgb, dim=1, keepdim=True)
#         rgb_max, _ = torch.max(x_rgb, dim=1, keepdim=True)
#         ir_avg  = torch.mean(x_ir,  dim=1, keepdim=True)
#         ir_max, _ = torch.max(x_ir,  dim=1, keepdim=True)

#         x_pool = torch.cat([rgb_avg, rgb_max, ir_avg, ir_max], dim=1)
#         attn = self.sigmoid(self.attn_conv(x_pool))   # [B,1,H,W]

#         # 使用 attention 调制输入（而不是 prototype，数值更稳）
#         attn = attn.expand(-1, C, -1, -1)

#         x_concat = torch.cat([
#             x_rgb * attn,
#             x_ir  * attn,
#             x_rgb,
#             x_ir
#         ], dim=1)   # [B, 4C, H, W]

#         x_re = rearrange(x_concat, 'b (g c) h w -> b (c g) h w', g=4, c=C)
#         feat = self.gc(x_re)

#         delta = self.offset_head(feat)

#         return delta

#三层版
# class CascadedProtoRegistration(nn.Module):
#     def __init__(self, channels, width):
#         """
#         channels: dict, 例如
#         {
#             "C5": 256,
#             "C4": 128,
#             "C3": 64
#         }
#         """
#         super().__init__()

#         self.pred_C5 = ResidualOffsetPredictor(channels[0], width)
#         self.pred_C4 = ResidualOffsetPredictor(channels[1], width*2)
#         self.pred_C3 = ResidualOffsetPredictor(channels[2], width*4)

#     def forward(self, feats_rgb, feats_ir):
#         """
#         feats_rgb / feats_ir:
#         {
#             "C5": [B, C5, H5, W5],
#             "C4": [B, C4, H4, W4],
#             "C3": [B, C3, H3, W3]
#         }
#         """

#         # ========== C5：粗对齐 ==========
#         x5_rgb, x5_ir = feats_rgb[0], feats_ir[0]
#         B, _, H5, W5 = x5_rgb.shape

#         grid5 = make_base_grid(B, H5, W5, x5_rgb.device)

#         delta5 = self.pred_C5(x5_rgb, x5_ir)
#         # ====== 修改点 ②：大尺度，但仍是残差 ======
#         delta5 = torch.tanh(delta5) * 0.2
#         # ==========================================

#         grid5_warp = grid5 + delta5.permute(0, 2, 3, 1)

#         x5_rgb_warp = F.grid_sample(
#             x5_rgb, grid5_warp,
#             mode='bilinear',
#             padding_mode='border',
#             align_corners=False
#         )

#         # ========== C4：中尺度修正 ==========
#         x4_rgb, x4_ir = feats_rgb[1], feats_ir[1]
#         B, _, H4, W4 = x4_rgb.shape

#         grid4 = make_base_grid(B, H4, W4, x4_rgb.device)

#         # ====== 修改点 ③：先上采样已有 offset ======
#         delta5_up = F.interpolate(
#             delta5, size=(H4, W4),
#             mode='bilinear', align_corners=False
#         )
#         # ============================================

#         # ====== 修改点 ④：先 warp，再预测残差 ======
#         grid4_init = grid4 + delta5_up.permute(0, 2, 3, 1)

#         x4_rgb_warp = F.grid_sample(
#             x4_rgb, grid4_init,
#             mode='bilinear',
#             padding_mode='border',
#             align_corners=False
#         )
#         # ============================================

#         delta4 = self.pred_C4(x4_rgb_warp, x4_ir)
#         delta4 = torch.tanh(delta4) * 0.05

#         grid4_warp = grid4_init + delta4.permute(0, 2, 3, 1)

#         x4_rgb_warp = F.grid_sample(
#             x4_rgb, grid4_warp,
#             mode='bilinear',
#             padding_mode='border',
#             align_corners=False
#         )

#         # ========== C3：细粒度修正 ==========
#         x3_rgb, x3_ir = feats_rgb[2], feats_ir[2]
#         B, _, H3, W3 = x3_rgb.shape

#         grid3 = make_base_grid(B, H3, W3, x3_rgb.device)

#         # ====== 修改点 ⑤：累计 offset 再上采样 ======
#         delta4_total = delta5_up + delta4
#         delta4_up = F.interpolate(
#             delta4_total, size=(H3, W3),
#             mode='bilinear', align_corners=False
#         )
#         # ==============================================

#         grid3_init = grid3 + delta4_up.permute(0, 2, 3, 1)

#         x3_rgb_warp = F.grid_sample(
#             x3_rgb, grid3_init,
#             mode='bilinear',
#             padding_mode='border',
#             align_corners=False
#         )

#         delta3 = self.pred_C3(x3_rgb_warp, x3_ir)
#         delta3 = torch.tanh(delta3) * 0.01

#         grid3_warp = grid3_init + delta3.permute(0, 2, 3, 1)

#         x3_rgb_final = F.grid_sample(
#             x3_rgb, grid3_warp,
#             mode='bilinear',
#             padding_mode='border',
#             align_corners=False
#         )

#         return  x3_rgb_final, x4_rgb_warp, x5_rgb_warp


import torch
import torch.nn as nn
import torch.nn.functional as F


class DeformableCrossModalAlign(nn.Module):
    """
    可变形跨模态对齐模块（DCMA）- 带损失开关 & 权重配置

    【训练模式】返回 (aligned_rgb, align_loss)
    【推理模式】返回 (aligned_rgb, None)

    所有损失均可通过 __init__ 参数独立控制：
      - enable_xxx: bool, 是否启用该损失
      - weight_xxx: float, 该损失的相对权重（仅当 enable=True 时生效）
    """
    def __init__(
        self,
        in_channels,
        # ===== 损失开关与权重 =====
        enable_grad_loss=False,      
        enable_mi_loss=False,        
        enable_smooth_loss=True,    
        enable_maxresp_loss=False,   
        enable_contrast_loss=False,  
        weight_grad=1.0,
        weight_mi=1.0,
        weight_smooth=1,
        weight_maxresp=0.3,
        weight_contrast=1,

        offset_scale=0.5,
        align_weight=1,           # 总损失缩放因子
        bin_num=32,

        # 对比损失专用
        contrast_temp=0.1,
    ):
        super().__init__()
        self.offset_scale = offset_scale
        self.align_weight = align_weight
        self.bin_num = bin_num

        # 损失开关
        self.enable_grad_loss = enable_grad_loss
        self.enable_mi_loss = enable_mi_loss
        self.enable_smooth_loss = enable_smooth_loss
        self.enable_maxresp_loss = enable_maxresp_loss
        self.enable_contrast_loss = enable_contrast_loss

        # 损失权重
        self.weight_grad = weight_grad
        self.weight_mi = weight_mi
        self.weight_smooth = weight_smooth
        self.weight_maxresp = weight_maxresp
        self.weight_contrast = weight_contrast

        self.contrast_temp = contrast_temp

        # 网络结构（不变）
        # self.encoder = nn.Conv2d(in_channels, in_channels // 2, 1, bias=False)
        self.offset_head = nn.Sequential(
            nn.Conv2d(in_channels*2, in_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.SiLU(),
            nn.Conv2d(in_channels // 4, 2, 1),
            nn.Tanh()
        )
        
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
        B, C, H, W = feat_ref.shape
        total_loss = 0.0
        valid_count = 0
        feat_ref = F.normalize(feat_ref, dim=1)
        feat_aligned = F.normalize(feat_aligned, dim=1)

        for b in range(B):
            ref = feat_ref[b]
            ali = feat_aligned[b]
            m = mask[b].squeeze(0)
            pos_idx = torch.nonzero(m > 0, as_tuple=False)
            if pos_idx.numel() == 0:
                continue

            ref_vecs = ref[:, pos_idx[:, 0], pos_idx[:, 1]].t()
            ali_vecs = ali[:, pos_idx[:, 0], pos_idx[:, 1]].t()
            sim = torch.mm(ref_vecs, ali_vecs.t()) / self.contrast_temp
            labels = torch.arange(sim.size(0)).to(sim.device)
            loss1 = F.cross_entropy(sim, labels)
            loss2 = F.cross_entropy(sim.t(), labels)
            total_loss += (loss1 + loss2) / 2.0
            valid_count += 1

        return total_loss / max(valid_count, 1)

    def forward(self, x):
        ir_feat, rgb_feat = x[0],x[1]
        B, C, H, W = ir_feat.shape
        
        # ===== 1. 特征对齐（始终执行） =====
        # ir_enc = self.encoder(ir_feat)
        # rgb_enc = self.encoder(rgb_feat)
        # ir_enc_shared, _ = torch.chunk(ir_enc, 2, dim=1)
        # rgb_enc_shared, _ = torch.chunk(rgb_enc, 2, dim=1)

        # offset = self.offset_head(torch.cat([ir_enc_shared, rgb_enc_shared], dim=1)).permute(0, 2, 3, 1) * self.offset_scale
        offset = self.offset_head(torch.cat([ir_feat, rgb_feat], dim=1)).permute(0, 2, 3, 1) * self.offset_scale

        grid = F.affine_grid(
            torch.eye(2, 3).unsqueeze(0).repeat(B, 1, 1).to(ir_feat.device),
            size=(B, C, H, W), align_corners=False
        )
        grid_aligned = grid + offset
        rgb_feat_aligned = F.grid_sample(
            rgb_feat, grid_aligned,
            mode='bilinear', padding_mode='border', align_corners=False
        )

        # ===== 2. 推理模式：跳过损失 =====
        if not self.training:
            return rgb_feat_aligned, None, offset

        # ===== 3. 训练模式：按开关计算损失 =====
        ir_heat = torch.mean(ir_feat, dim=1, keepdim=True)
        rgb_heat_aligned = torch.mean(rgb_feat_aligned, dim=1, keepdim=True)
        ir_mask = (ir_heat > torch.mean(ir_heat)) * 1.0
        rgb_mask = (rgb_heat_aligned > torch.mean(rgb_heat_aligned)) * 1.0
        target_mask = torch.min(ir_mask, rgb_mask)

        total_loss = 0.0
        loss_count = 0

        # ---- 梯度一致性损失 ----
        if self.enable_grad_loss:
            ir_grad_x, ir_grad_y, ir_grad_mag = self.compute_gradients(ir_heat)
            rgb_grad_x, rgb_grad_y, rgb_grad_mag = self.compute_gradients(rgb_heat_aligned)
            grad_loss_x = F.mse_loss(ir_grad_x * target_mask, rgb_grad_x * target_mask)
            grad_loss_y = F.mse_loss(ir_grad_y * target_mask, rgb_grad_y * target_mask)
            grad_loss_mag = F.mse_loss(ir_grad_mag * target_mask, rgb_grad_mag * target_mask)
            grad_loss = 0.4 * grad_loss_x + 0.4 * grad_loss_y + 0.2 * grad_loss_mag
            total_loss += self.weight_grad * grad_loss
            loss_count += 1

        # ---- 互信息最小化损失 ----
        if self.enable_mi_loss:
            mi_loss = self._heatmap_mi_min_loss(ir_heat * target_mask, rgb_heat_aligned * target_mask)
            total_loss += self.weight_mi * mi_loss
            loss_count += 1

        # ---- 平滑性损失 ----
        if self.enable_smooth_loss:
            smooth_loss = self._spatial_smooth_loss(rgb_feat_aligned * target_mask)
            total_loss += self.weight_smooth * smooth_loss
            loss_count += 1

        # ---- 最大响应对齐损失 ----
        if self.enable_maxresp_loss:
            max_resp_loss = self._max_response_align_loss(ir_feat, rgb_feat_aligned, target_mask)
            total_loss += self.weight_maxresp * max_resp_loss
            loss_count += 1

        # ---- 对比对齐损失 ----
        if self.enable_contrast_loss:
            contrastive_loss = self._contrastive_align_loss(ir_feat, rgb_feat_aligned, target_mask)
            total_loss += self.weight_contrast * contrastive_loss
            loss_count += 1

        # 若所有损失都关闭，则总损失为0
        align_loss = self.align_weight * (total_loss / max(loss_count, 1)) if loss_count > 0 else torch.tensor(0.0, device=ir_feat.device)

        return rgb_feat_aligned, align_loss,offset

    # ==================== 自监督损失函数（保持不变） ====================
    def _heatmap_mi_min_loss(self, heat_ref, heat_aligned):
        B = heat_ref.shape[0]
        mi_total = 0.0
        for b in range(B):
            h_ref = heat_ref[b, 0].flatten()
            h_ali = heat_aligned[b, 0].flatten()
            if h_ref.max() <= h_ref.min() or h_ali.max() <= h_ali.min():
                continue
            h_ref = ((h_ref - h_ref.min()) / (h_ref.max() - h_ref.min() + 1e-8) * (self.bin_num - 1)).long()
            h_ali = ((h_ali - h_ali.min()) / (h_ali.max() - h_ali.min() + 1e-8) * (self.bin_num - 1)).long()
            joint_hist = torch.bincount(h_ref * self.bin_num + h_ali, minlength=self.bin_num**2).float()
            hist_ref = torch.bincount(h_ref, minlength=self.bin_num).float()
            hist_ali = torch.bincount(h_ali, minlength=self.bin_num).float()
            joint_p = joint_hist / (joint_hist.sum() + 1e-8)
            p_ref = hist_ref / (hist_ref.sum() + 1e-8)
            p_ali = hist_ali / (hist_ali.sum() + 1e-8)
            p_ref_ali = p_ref.unsqueeze(1) * p_ali.unsqueeze(0)
            mi = joint_p * torch.log((joint_p + 1e-8) / (p_ref_ali.flatten() + 1e-8))
            mi_total += mi.sum()
        return mi_total / max(B, 1)

    def _spatial_smooth_loss(self, feat):
        grad_x = torch.abs(feat[:, :, :, 1:] - feat[:, :, :, :-1])
        grad_y = torch.abs(feat[:, :, 1:, :] - feat[:, :, :-1, :])
        return (grad_x.mean() + grad_y.mean()) / 2

    def _max_response_align_loss(self, feat_ref, feat_aligned, mask):
        B, C, H, W = feat_ref.shape
        loss = 0.0
        count = 0
        for b in range(B):
            f_ref = feat_ref[b] * mask[b]
            f_ali = feat_aligned[b] * mask[b]
            if f_ref.sum() < 1e-8 or f_ali.sum() < 1e-8:
                continue
            y_ref, x_ref = torch.unravel_index(torch.argmax(f_ref), (H, W))
            y_ali, x_ali = torch.unravel_index(torch.argmax(f_ali), (H, W))
            loss += (torch.abs(x_ref - x_ali) + torch.abs(y_ref - y_ali)) / (H + W)
            count += 1
        return loss / max(count, 1)