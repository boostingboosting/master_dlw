import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .conv import Conv,SpatialAttention
from .block import C3k, Bottleneck  
"""
class SoftHyperedgeGeneration(nn.Module):
    def __init__(self, node_dim, num_hyperedges, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.num_hyperedges = num_hyperedges
        self.head_dim = node_dim // num_heads

        self.prototype_base = nn.Parameter(torch.Tensor(num_hyperedges, node_dim))
        nn.init.xavier_uniform_(self.prototype_base)
        
        self.context_net_rgb = nn.Linear(2 * node_dim, num_hyperedges * node_dim)
        self.pre_head_proj_rgb = nn.Linear(node_dim, node_dim)
        
        self.context_net_ir = nn.Linear(2 * node_dim, num_hyperedges * node_dim)
        self.pre_head_proj_ir = nn.Linear(node_dim, node_dim)

        self.dropout = nn.Dropout(dropout)
        self.scaling = math.sqrt(self.head_dim)

    def forward(self, x_rgb, x_ir):
        B, N, D = x_rgb.shape
        avg_context_rgb = x_rgb.mean(dim=1)         
        max_context_rgb, _ = x_rgb.max(dim=1)        
        context_cat_rgb = torch.cat([avg_context_rgb, max_context_rgb], dim=-1) 
        
        prototype_offsets_rgb = self.context_net_rgb(context_cat_rgb).view(B, self.num_hyperedges, D) 
        prototypes_rgb = self.prototype_base.unsqueeze(0) + prototype_offsets_rgb               
        
        X_proj_rgb = self.pre_head_proj_rgb(x_rgb)  
        X_heads_rgb = X_proj_rgb.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        proto_heads_rgb = prototypes_rgb.view(B, self.num_hyperedges, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        X_heads_flat_rgb = X_heads_rgb.reshape(B * self.num_heads, N, self.head_dim)
        proto_heads_flat_rgb = proto_heads_rgb.reshape(B * self.num_heads, self.num_hyperedges, self.head_dim).transpose(1, 2)
        
        # 4. 计算相似度（参与度logits）（论文公式7）
        # S = (X_heads · P_heads^T) / sqrt(D_head)
        logits_rgb = torch.bmm(X_heads_flat_rgb, proto_heads_flat_rgb) / self.scaling  
        logits_rgb = logits_rgb.view(B, self.num_heads, N, self.num_hyperedges).mean(dim=1) 
        logits_rgb = self.dropout(logits_rgb)   
        


        #ir
        avg_context_ir = x_ir.mean(dim=1)         
        max_context_ir, _ = x_ir.max(dim=1)        
        context_cat_ir = torch.cat([avg_context_ir, max_context_ir], dim=-1) 
        
        prototype_offsets_ir = self.context_net_ir(context_cat_ir).view(B, self.num_hyperedges, D) 
        prototypes_ir = self.prototype_base.unsqueeze(0) + prototype_offsets_ir               
        
        X_proj_ir = self.pre_head_proj_ir(x_ir)  
        X_heads_ir = X_proj_ir.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        proto_heads_ir = prototypes_ir.view(B, self.num_hyperedges, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        X_heads_flat_ir = X_heads_ir.reshape(B * self.num_heads, N, self.head_dim)
        proto_heads_flat_ir = proto_heads_ir.reshape(B * self.num_heads, self.num_hyperedges, self.head_dim).transpose(1, 2)
        
        # 4. 计算相似度（参与度logits）（论文公式7）
        # S = (X_heads · P_heads^T) / sqrt(D_head)
        logits_ir = torch.bmm(X_heads_flat_ir, proto_heads_flat_ir) / self.scaling  
        logits_ir = logits_ir.view(B, self.num_heads, N, self.num_hyperedges).mean(dim=1) 
        logits_ir = self.dropout(logits_ir)  

        # 5. Softmax得到软分配矩阵A（论文公式8）
        # 沿节点维度归一化：对于每个超边，所有节点的参与度和为1
        return F.softmax(logits_rgb, dim=1), F.softmax(logits_rgb, dim=1) # A ∈ [0,1]^{B×N×M},N表示节点数，M表示超边数
"""
# class SoftHyperedgeGeneration(nn.Module):
#     def __init__(self, node_dim, num_hyperedges, num_heads=4, dropout=0.1):
#         super().__init__()
#         self.num_heads = num_heads
#         self.num_hyperedges = num_hyperedges
#         self.head_dim = node_dim // num_heads

#         self.prototype_base = nn.Parameter(torch.Tensor(num_hyperedges, node_dim))
#         nn.init.xavier_uniform_(self.prototype_base)
        
#         self.context_net = nn.Linear(2 * node_dim, num_hyperedges * node_dim)
#         self.pre_head_proj = nn.Linear(node_dim, node_dim)
        
#         self.dropout = nn.Dropout(dropout)
#         self.scaling = math.sqrt(self.head_dim)

#     def forward(self, X):
#         B, N, D = X.shape
#         avg_context = X.mean(dim=1)         
#         max_context, _ = X.max(dim=1)        
#         context_cat = torch.cat([avg_context, max_context], dim=-1) 
        
#         prototype_offsets = self.context_net(context_cat).view(B, self.num_hyperedges, D) 
#         prototypes = self.prototype_base.unsqueeze(0) + prototype_offsets               
        
#         X_proj = self.pre_head_proj(X)  
#         X_heads = X_proj.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
#         proto_heads = prototypes.view(B, self.num_hyperedges, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
#         X_heads_flat = X_heads.reshape(B * self.num_heads, N, self.head_dim)
#         proto_heads_flat = proto_heads.reshape(B * self.num_heads, self.num_hyperedges, self.head_dim).transpose(1, 2)
        
#         logits = torch.bmm(X_heads_flat, proto_heads_flat) / self.scaling  
#         logits = logits.view(B, self.num_heads, N, self.num_hyperedges).mean(dim=1) 
#         logits = self.dropout(logits)   
        
#         return F.softmax(logits, dim=1)

# class SoftHGNN(nn.Module):
#     def __init__(self, embed_dim, num_hyperedges_intra=8, num_hyperedges_inter=4, num_heads=4, dropout=0.1,epsilon=0.5):
#         super().__init__()
#         # self.edge_generator_rgb = SoftHyperedgeGeneration(embed_dim, num_hyperedges_intra, num_heads, dropout)
#         # self.edge_proj_rgb = nn.Sequential(
#         #     nn.Linear(embed_dim, embed_dim ),
#         #     nn.GELU()
#         # )
#         # self.node_proj_rgb = nn.Sequential(
#         #     nn.Linear(embed_dim, embed_dim ),
#         #     nn.GELU()
#         # )


#         # self.edge_generator_ir = SoftHyperedgeGeneration(embed_dim, num_hyperedges_intra, num_heads, dropout)
#         # self.edge_proj_ir = nn.Sequential(
#         #     nn.Linear(embed_dim, embed_dim ),
#         #     nn.GELU()
#         # )
#         # self.node_proj_ir = nn.Sequential(
#         #     nn.Linear(embed_dim, embed_dim ),
#         #     nn.GELU()
#         # )

#         self.crossHg = HyperComputeModule(embed_dim,embed_dim,epsilon)
#         # self.crossHg = BiCrossAttentionMinimal(dim=embed_dim, num_heads=num_heads)
#         # self.crossHg = BiCrossAttentionWithSinusoidalPE(dim=embed_dim, num_heads=num_heads)

        
#     def forward(self, x_rgb, x_ir):
#         # # print(self.crossHg)
#         # # 获取单模态超边
#         # A_rgb = self.edge_generator_rgb(x_rgb) #每个节点对超边的参与度
#         # He_rgb = torch.bmm(A_rgb.transpose(1, 2), x_rgb) 
#         # He_rgb = self.edge_proj_rgb(He_rgb)

#         # A_ir = self.edge_generator_ir(x_ir)
#         # He_ir = torch.bmm(A_ir.transpose(1, 2), x_ir)
#         # He_ir = self.edge_proj_ir(He_ir)

#         # # 超图的超图，更新单模态超边
#         # He_rgb, He_ir = self.crossHg(He_rgb.detach(), He_ir.detach())
#         # # He_rgb, He_ir = self.crossHg(He_rgb, He_ir)

#         # # 更新节点
#         # x_rgb_new = torch.bmm(A_rgb, He_rgb) 
#         # x_rgb_new = self.node_proj_rgb(x_rgb_new)

#         # x_ir_new = torch.bmm(A_ir, He_ir) 
#         # x_ir_new = self.node_proj_ir(x_ir_new)

#         # x_rgb_new = x_rgb_new + x_rgb
#         # x_ir_new = x_ir_new + x_ir
#         # return x_rgb_new, x_ir_new

#         return self.crossHg(x_rgb.detach(), x_ir.detach())


class MessageAgg(nn.Module):
    def __init__(self, agg_method="mean"):
        super().__init__()
        self.agg_method = agg_method

    def forward(self, X, path):
        """
            X: [n_node, dim]
            path: col(source) -> row(target)
        """
        X = torch.matmul(path, X)
        if self.agg_method == "mean":
            norm_out = 1 / torch.sum(path, dim=2, keepdim=True)
            norm_out[torch.isinf(norm_out)] = 0
            X = norm_out * X
            return X
        elif self.agg_method == "sum":
            pass
        return X

class HyPConv(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.fc = nn.Linear(c1, c2)
        self.v2e = MessageAgg(agg_method="mean")
        self.e2v = MessageAgg(agg_method="mean")

    def forward(self, x, H):
        x = self.fc(x)
        # v -> e
        E = self.v2e(x, H.transpose(1, 2).contiguous())
        # e -> v
        x = self.e2v(E, H)

        return x

def compute_unified_distance(He_rgb, He_ir):
        """
        计算统一相似度矩阵
        分别计算模态内和跨模态相似度，拼接后整体归一化
        """
        B, M, D = He_rgb.shape

        # RGB模态内
        rgb_intra = torch.cdist(He_rgb, He_rgb)
        # IR模态内
        ir_intra = torch.cdist(He_ir, He_ir)
        
        # 跨模态相似度
        cross_rgb = torch.cdist(He_rgb, He_ir)
        cross_ir = cross_rgb.transpose(1, 2)

        # 分别归一化三个子矩阵。使得每个超边公平关注模态内和跨模态
        rgb_intra_norm = F.softmax(rgb_intra, dim=-2)  # 每列和为1
        ir_intra_norm = F.softmax(ir_intra, dim=-2)    # 每列和为1
        cross_rgb_norm = F.softmax(cross_rgb, dim=-2)          # 每列和为1
        cross_ir_norm = F.softmax(cross_ir, dim=-2)          # 每列和为1
        
        # 构建统一矩阵 [2M, 2M]
        # 左上: rgb_intra, 右上: cross
        # 左下: cross^T, 右下: ir_intra
        unified = torch.zeros(B, 2*M, 2*M, device=He_rgb.device)
        
        unified[:, :M, :M] = rgb_intra_norm      # RGB模态内
        unified[:, :M, M:] = cross_rgb_norm          # RGB->IR跨模态
        unified[:, M:, :M] = cross_ir_norm  # IR->RGB跨模态
        unified[:, M:, M:] = ir_intra_norm       # IR模态内
        
        # # 整体归一化：每行对所有列做softmax
        # # 这样模态内和跨模态的权重公平竞争
        # unified_norm = F.softmax(unified, dim=-1) #会导致更关注模态内
        
        # return unified_norm
        return unified

import torch
import torch.nn.functional as F

def compute_unified_similarity(He_rgb, He_ir, eps: float = 1e-6):
    """
    计算统一相似度矩阵（分块 min-max 归一化）
    - 模态内：RGB-RGB, IR-IR
    - 跨模态：RGB-IR, IR-RGB
    最终返回 unified: [B, 2M, 2M]，四个象限分别做 min-max 归一化（按列归一化：dim=-2）
    """
    B, M, D = He_rgb.shape

    # ========================= # ===== 修改点 1：使用 cosine 相似度 =====
    # 先做 L2 归一化，cosine = dot
    He_rgb_n = F.normalize(He_rgb, p=2, dim=-1)  # [B, M, D]
    He_ir_n  = F.normalize(He_ir,  p=2, dim=-1)  # [B, M, D]

    # RGB 模态内相似度: [B, M, M]
    rgb_intra = torch.bmm(He_rgb_n, He_rgb_n.transpose(1, 2))
    # IR 模态内相似度: [B, M, M]
    ir_intra  = torch.bmm(He_ir_n,  He_ir_n.transpose(1, 2))
    # 跨模态相似度 RGB->IR: [B, M, M]
    cross_rgb = torch.bmm(He_rgb_n, He_ir_n.transpose(1, 2))
    # IR->RGB
    cross_ir  = cross_rgb.transpose(1, 2)
    # ========================= # =======================================

    # ========================= # ===== 修改点 2：softmax -> min-max 归一化（分块）=====
    def minmax_norm(mat: torch.Tensor, dim: int = -2, eps: float = 1e-6):
        """
        min-max 归一化到 [0,1]，按 dim 维度做（保持你原先 dim=-2 的“按列归一化”语义）
        mat: [B, M, M]
        """
        m_min = mat.amin(dim=dim, keepdim=True)
        m_max = mat.amax(dim=dim, keepdim=True)
        return (mat - m_min) / (m_max - m_min + eps)

    rgb_intra_norm = minmax_norm(rgb_intra, dim=-2, eps=eps)
    ir_intra_norm  = minmax_norm(ir_intra,  dim=-2, eps=eps)
    cross_rgb_norm = minmax_norm(cross_rgb, dim=-2, eps=eps)
    cross_ir_norm  = minmax_norm(cross_ir,  dim=-2, eps=eps)
    # ========================= # ====================================================

    # 构建统一矩阵 [B, 2M, 2M]
    unified = torch.zeros(B, 2 * M, 2 * M, device=He_rgb.device, dtype=He_rgb.dtype)

    unified[:, :M, :M] = rgb_intra_norm     # RGB 模态内
    unified[:, :M, M:] = cross_rgb_norm     # RGB -> IR
    unified[:, M:, :M] = cross_ir_norm      # IR  -> RGB
    unified[:, M:, M:] = ir_intra_norm      # IR  模态内

    # unified = torch.zeros(B, 2 * M, 2 * M, device=He_rgb.device, dtype=He_rgb.dtype)

    # unified[:, :M, :M] = rgb_intra     # RGB 模态内
    # unified[:, :M, M:] = cross_rgb     # RGB -> IR
    # unified[:, M:, :M] = cross_ir      # IR  -> RGB
    # unified[:, M:, M:] = ir_intra      # IR  模态内

    return unified


class HyperComputeModule(nn.Module):
    def __init__(self, c1, c2, threshold=0.5):
        super().__init__()
        self.threshold = threshold
        self.hgconv = HyPConv(c1, c2)
        # self.bn = nn.BatchNorm2d(c2)
        # self.act = nn.SiLU()

    def forward(self, rgb, ir):
        # b, c, h, w = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        # x = x.view(b, c, -1).transpose(1, 2).contiguous()
        # feature = x.clone()
        # distance = torch.cdist(feature, feature)
        B,M,D = rgb.shape
        x = torch.cat([rgb, ir], dim=1)  # [B, 2M, D]
        rgb_f = rgb.clone()
        ir_f = ir.clone()
        # distance = compute_unified_distance(rgb_f, ir_f)
        # hg = distance < self.threshold  #硬超边

        # # distance = torch.cdist(x, x)
        # # print(torch.min(distance), torch.max(distance))

        similarity = compute_unified_similarity(rgb_f, ir_f)
        # # hg = similarity > self.threshold  #硬超边
        mask = similarity < self.threshold  #软超边
        hg = torch.where(mask, torch.tensor(0.0), similarity)
        hg = hg.float().to(x.device).to(x.dtype)
        x = self.hgconv(x, hg).to(x.device).to(x.dtype) + x
        rgb = x[:, :M, :]
        ir = x[:, M:, :]
        # x = x.transpose(1, 2).contiguous().view(b, c, h, w)
        # x = self.act(self.bn(x))

        return rgb, ir


"""
class SoftHGNN(nn.Module):
    def __init__(self, embed_dim, num_hyperedges_intra=8, num_hyperedges_inter=4, num_heads=4, dropout=0.1,epsilon=0.5):
        super().__init__()
        self.edge_generator = SoftHyperedgeGeneration(embed_dim, num_hyperedges_intra, num_heads, dropout)
        # 超边特征投影（论文公式10）：σ(W_e·He)
        self.edge_proj_rgb = nn.Sequential(
            nn.Linear(embed_dim, embed_dim ),
            nn.GELU()
        )
        # 节点特征投影（论文公式12）：σ(W_n·X~)
        self.node_proj_rgb = nn.Sequential(
            nn.Linear(embed_dim, embed_dim ),
            nn.GELU()
        )

        self.edge_proj_ir = nn.Sequential(
            nn.Linear(embed_dim, embed_dim ),
            nn.GELU()
        )
        self.node_proj_ir = nn.Sequential(
            nn.Linear(embed_dim, embed_dim ),
            nn.GELU()
        )

        self.crossHg = HyperComputeModule(embed_dim,embed_dim,epsilon)
        # self.crossHg = BiCrossAttentionMinimal(dim=embed_dim, num_heads=num_heads)
        # self.delta = ExistDeltaHead(embed_dim)
        # print("num_hyperedges_inter:",num_hyperedges_inter)
        # print("embed_dim:",embed_dim)
        
    def forward(self, x_rgb, x_ir):
        # 获取单模态超边
        A_rgb,A_ir = self.edge_generator(x_rgb,x_ir) #每个节点对超边的参与度

        He_rgb = torch.bmm(A_rgb.transpose(1, 2), x_rgb) #聚合超边
        He_rgb = self.edge_proj_rgb(He_rgb) #增强超边表示。 # He' = σ(W_e·He) ∈ ℝ^{B×M×D}（超边特征变换）
        He_ir = torch.bmm(A_ir.transpose(1, 2), x_ir)
        He_ir = self.edge_proj_ir(He_ir)
        #超边得超边
        He_rgb, He_ir = self.crossHg(He_rgb.detach(), He_ir.detach())
        # delta_logits = self.delta(He_rgb, He_ir)
        # delta = torch.sigmoid(delta_logits).unsqueeze(2)


        # 更新节点
        # He_rgb = He_rgb+He_rgb_new
        x_rgb_new = torch.bmm(A_rgb, He_rgb) #超边→顶点传播。X~ = A·He' ∈ ℝ^{B×N×D}
        x_rgb_new = self.node_proj_rgb(x_rgb_new) #  # X' = σ(W_n·X~) ∈ ℝ^{B×N×D}（节点特征变换）

        # He_ir = He_ir+He_ir_new
        x_ir_new = torch.bmm(A_ir, He_ir) #
        x_ir_new = self.node_proj_ir(x_ir_new)

        # x_rgb_new = (1-delta)*(x_rgb_new + x_rgb)
        # x_ir_new = delta*(x_ir_new + x_ir)
        # X_new = torch.cat([x_rgb_new,x_ir_new], dim=-1)
        x_rgb_new = x_rgb_new + x_rgb
        x_ir_new = x_ir_new + x_ir
        return x_rgb_new, x_ir_new
"""
# class SoftHGBlock(nn.Module):
#     def __init__(self, embed_dim, num_hyperedges_intra=8, num_hyperedges_inter=4, num_heads=8, dropout=0.1, epsilon=0.7, align=True):
#         super().__init__()
#         self.embed_dim = embed_dim
#         # self.cb = CBAM(embed_dim)
#         # self.cb = SPExist(embed_dim)
#         self.cv = Conv(2*embed_dim, embed_dim, k=3, p=1)
#         # print("num_hyperedges_intra,num_hyperedges_inter,num_heads:",num_hyperedges_intra,num_hyperedges_inter,num_heads)
#         self.softhgnn = SoftHGNN(
#             embed_dim=embed_dim,
#             num_hyperedges_intra=num_hyperedges_intra,
#             num_hyperedges_inter=num_hyperedges_inter,
#             num_heads=num_heads,
#             dropout=dropout,
#             epsilon=epsilon
#         )
#         # self.enhance = AdaptiveEnhance(embed_dim)
#         self.align=align
        
#     def forward(self, x):
#         if self.align:
#             x_rgb, x_ir, grid = x[0],x[1],x[2]
#             x_rgb = F.grid_sample(
#                     x_rgb, grid,
#                     align_corners=False, mode='bilinear', padding_mode='border'
#                 )
#         else:
#             x_rgb, x_ir = x[0],x[1]

#         # x_rgb, x_ir, grid = x[0],x[1],x[2]
#         # x_rgb = F.grid_sample(
#         #         x_rgb, grid,
#         #         align_corners=False, mode='bilinear', padding_mode='border'
#         #     )
#         e=None
#         # x_rgb, e = self.cb(x_rgb)
#         # x_rgb=x_rgb.detach()
#         # x_ir=x_ir.detach()
#         # x_rgb, x_ir = x[0],x[1]
#         # x_rgb, x_ir = self.enhance(x_rgb, x_ir)
#         B, C, H, W = x_rgb.shape
#         tokens_rgb = x_rgb.flatten(2).transpose(1, 2) #B,HW,C
#         tokens_ir = x_ir.flatten(2).transpose(1, 2)
#         tokens_rgb, tokens_ir = self.softhgnn(tokens_rgb, tokens_ir)  
#         tokens_rgb = tokens_rgb.transpose(1, 2).view(B, C, H, W)
#         tokens_ir = tokens_ir.transpose(1, 2).view(B, C, H, W)
#         # tokens_rgb = e*tokens_rgb
#         # return tokens_rgb+tokens_ir
#         x_out = torch.cat([tokens_rgb, tokens_ir], dim=1)
#         x_out = self.cv(x_out)
#         # print("x_out.shape:",x_out.shape)
#         # return x_out,e
#         # return x_out
#         if self.align:
#             return x_out,e
#         return x_out
        

class SoftHyperedgeGeneration(nn.Module):
    def __init__(self, node_dim, num_hyperedges, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.num_hyperedges = num_hyperedges
        self.head_dim = node_dim // num_heads

        self.prototype_base = nn.Parameter(torch.Tensor(num_hyperedges, node_dim))
        nn.init.xavier_uniform_(self.prototype_base)
        
        self.context_net = nn.Linear(2 * node_dim, num_hyperedges * node_dim)   
        self.pre_head_proj = nn.Linear(node_dim, node_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scaling = math.sqrt(self.head_dim)

    def forward(self, X):
        B, N, D = X.shape

        avg_context = X.mean(dim=1)           
        max_context, _ = X.max(dim=1)           
        context_cat = torch.cat([avg_context, max_context], dim=-1) 
        
        prototype_offsets = self.context_net(context_cat).view(B, self.num_hyperedges, D) 
        prototypes = self.prototype_base.unsqueeze(0) + prototype_offsets               
        
        X_proj = self.pre_head_proj(X)
        X_heads = X_proj.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        proto_heads = prototypes.view(B, self.num_hyperedges, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        X_heads_flat = X_heads.reshape(B * self.num_heads, N, self.head_dim)
        proto_heads_flat = proto_heads.reshape(B * self.num_heads, self.num_hyperedges, self.head_dim).transpose(1, 2)
        
        logits = torch.bmm(X_heads_flat, proto_heads_flat) / self.scaling  
        logits = logits.view(B, self.num_heads, N, self.num_hyperedges).mean(dim=1)  
        logits = self.dropout(logits) 
        return F.softmax(logits, dim=1)

class SoftHGNN(nn.Module):
    def __init__(self, embed_dim, num_hyperedges=16, num_heads=4, dropout=0.1):
        super().__init__()
        self.edge_generator = SoftHyperedgeGeneration(embed_dim, num_hyperedges, num_heads, dropout)

        self.edge_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim ),
            nn.GELU()
        )
        self.node_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim ),
            nn.GELU()
        )
        
    def forward(self, X):
        A = self.edge_generator(X) 

        He = torch.bmm(A.transpose(1, 2), X)
        He = self.edge_proj(He)

        X_new = torch.bmm(A, He) 
        X_new = self.node_proj(X_new)
        return X_new + X

class SoftHGBlock(nn.Module):
    def __init__(self, embed_dim, num_hyperedges=16, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.softhgnn = SoftHGNN(
            embed_dim=embed_dim,
            num_hyperedges=num_hyperedges,
            num_heads=num_heads,
            dropout=dropout
        )
        
    def forward(self, x):
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2) 
        tokens = self.softhgnn(tokens)  
        x_out = tokens.transpose(1, 2).view(B, C, H, W)
        return x_out 
        
class FusionModule(nn.Module):
    def __init__(self, C, adjust_channels):
        super().__init__()
        
        self.downsample = nn.AvgPool2d(kernel_size=2)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        if adjust_channels:
            self.conv_out = Conv(4 * C, C, 1)
        else:
            self.conv_out = Conv(3 * C, C, 1)
        
    def forward(self, x):
        x0_ds = self.downsample(x[0])
        x2_up = self.upsample(x[2])
        x_cat = torch.cat([x0_ds, x[1], x2_up], dim=1)
        out = self.conv_out(x_cat)
        return out

class F2SoftHG(nn.Module):
    def __init__(self, c1, c2, n=1, c3k=False, shortcut=False, g=1, e=0.5, adjust_channels=True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 3 * self.c, 1, 1)
        self.cv2 = Conv((4 + n) * self.c, c2, 1) 
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )
        self.fuse = FusionModule(c1, adjust_channels)
        self.softhgbranch1 = SoftHGBlock(embed_dim=self.c, 
                                   num_hyperedges=8, 
                                   num_heads=8,
                                   dropout=0.1)
        self.softhgbranch2 = SoftHGBlock(embed_dim=self.c, 
                                   num_hyperedges=8, 
                                   num_heads=8,
                                   dropout=0.1)
                    
    def forward(self, X):
        x = self.fuse(X)
        y = list(self.cv1(x).chunk(3, 1))
        softhg_out1 = self.softhgbranch1(y[1])
        softhg_out2 = self.softhgbranch2(y[1])
        y.extend(m(y[-1]) for m in self.m)
        y[1] = softhg_out1
        y.append(softhg_out2)
        return self.cv2(torch.cat(y, 1))

class ShapeAlignConv(nn.Module):
    def __init__(self, in_channels, adjust_channels=True):
        super().__init__()
        self.adjust_channels = adjust_channels
        self.downsample = nn.AvgPool2d(kernel_size=2)
        if adjust_channels:
            self.conv = Conv(in_channels, in_channels * 2, 1)
    
    def forward(self, x):
        x = self.downsample(x)
        if self.adjust_channels:
            x = self.conv(x)
        return x

class MergeConv(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = Conv(in_channels * 2, in_channels, 1)
    def forward(self, x):
        x_cat = torch.cat(x, dim=1)
        return self.conv(x_cat)


class ChannelAttention(nn.Module):
    """Channel-attention module https://github.com/open-mmlab/mmdetection/tree/v3.0.0rc1/configs/rtmdet."""

    def __init__(self, channels: int) -> None:
        """Initializes the class and sets the basic configurations and instance variables required."""
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies forward pass using activation on convolutions of the input, optionally using batch normalization."""
        return x * self.act(self.fc(self.pool(x)))

class SpatialAttention(nn.Module):
    """Spatial-attention module."""

    def __init__(self, kernel_size=7):
        """Initialize Spatial-attention module with kernel size argument."""
        super().__init__()
        assert kernel_size in {3, 7}, "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        """Apply channel and spatial attention on input for feature recalibration."""
        return x * self.act(self.cv1(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, c1, kernel_size=7):
        """Initialize CBAM with given input channel (c1) and kernel size."""
        super().__init__()
        self.channel_attention = ChannelAttention(c1)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        """Applies the forward pass through C1 module."""
        return self.spatial_attention(self.channel_attention(x))



class ExistUAV(nn.Module):
    """Channel-attention module https://github.com/open-mmlab/mmdetection/tree/v3.0.0rc1/configs/rtmdet."""

    def __init__(self, channels: int) -> None:
        """Initializes the class and sets the basic configurations and instance variables required."""
        super().__init__()
        self.pool_avg = nn.AdaptiveAvgPool2d(1)
        self.pool_max = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Conv2d(2*channels, 1, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies forward pass using activation on convolutions of the input, optionally using batch normalization."""
        pavg=self.pool_avg(x)
        pmax = self.pool_max(x)
        return self.act(self.fc(torch.cat([self.pool_avg(x),self.pool_max(x)], dim=1)))

class Sp(nn.Module):
    """Spatial-attention module."""

    def __init__(self, kernel_size=7):
        """Initialize Spatial-attention module with kernel size argument."""
        super().__init__()
        assert kernel_size in {3, 7}, "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        """Apply channel and spatial attention on input for feature recalibration."""
        return self.act(self.cv1(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))

class SPExist(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, c1, kernel_size=7):
        """Initialize CBAM with given input channel (c1) and kernel size."""
        super().__init__()
        self.exist = ExistUAV(c1)
        self.sp = Sp(kernel_size)

    def forward(self, x):
        """Applies the forward pass through C1 module."""
        e= self.exist(x)
        sp=self.sp(x)
        return x*e*sp, e




import math


class BiCrossAttentionMinimal(nn.Module):
    """
    最简双向交叉注意力（超边级别）：
      - RGB 超边作为 Query，从 IR 超边 Key/Value 聚合（RGB <- IR）
      - IR  超边作为 Query，从 RGB 超边 Key/Value 聚合（IR  <- RGB）

    不包含：topk、dropedge、gate、dropout 等可选项（便于先验证核心想法）
    输入:
      He_rgb: [B, Mr, D]
      He_ir : [B, Mi, D]
    输出:
      He_rgb_new, He_ir_new: 同形状
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        # RGB <- IR
        self.q_rgb = nn.Linear(dim, dim, bias=False)
        self.k_ir  = nn.Linear(dim, dim, bias=False)
        self.v_ir  = nn.Linear(dim, dim, bias=False)
        self.o_rgb = nn.Linear(dim, dim, bias=False)

        # IR <- RGB
        self.q_ir  = nn.Linear(dim, dim, bias=False)
        self.k_rgb = nn.Linear(dim, dim, bias=False)
        self.v_rgb = nn.Linear(dim, dim, bias=False)
        self.o_ir  = nn.Linear(dim, dim, bias=False)

    def _split_heads(self, x):
        # x: [B, N, D] -> [B, H, N, Dh]
        B, N, D = x.shape
        return x.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        # x: [B, H, N, Dh] -> [B, N, D]
        B, H, N, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, N, H * Dh)

    def _cross_attn(self, Q, K, V):
        """
        Q: [B, Nq, D], K/V: [B, Nk, D]
        return: [B, Nq, D]
        """
        q = self._split_heads(Q)  # [B,H,Nq,Dh]
        k = self._split_heads(K)  # [B,H,Nk,Dh]
        v = self._split_heads(V)  # [B,H,Nk,Dh]

        attn_logits = torch.matmul(q, k.transpose(-1, -2)) / self.scale  # [B,H,Nq,Nk]
        attn = F.softmax(attn_logits, dim=-1)                            # [B,H,Nq,Nk]
        out = torch.matmul(attn, v)                                      # [B,H,Nq,Dh]
        out = self._merge_heads(out)                                     # [B,Nq,D]
        return out

    def forward(self, He_rgb, He_ir):
        # -------- RGB <- IR --------
        Qr = self.q_rgb(He_rgb)
        Ki = self.k_ir(He_ir)
        Vi = self.v_ir(He_ir)
        msg_rgb = self.o_rgb(self._cross_attn(Qr, Ki, Vi))  # [B,Mr,D]

        # -------- IR <- RGB --------
        Qi = self.q_ir(He_ir)
        Kr = self.k_rgb(He_rgb)
        Vr = self.v_rgb(He_rgb)
        msg_ir = self.o_ir(self._cross_attn(Qi, Kr, Vr))    # [B,Mi,D]

        # 残差更新（最小实现）
        He_rgb_new = He_rgb + msg_rgb
        He_ir_new  = He_ir  + msg_ir
        return He_rgb_new, He_ir_new


import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class BiCrossAttentionWithSinusoidalPE(nn.Module):
    """
    双向交叉注意力（超边级别）+ 正弦余弦位置编码：
      - 非可学习的位置编码，固定数学规则生成
      - RGB/IR 超边分别生成对应长度的位置编码
    输入:
      He_rgb: [B, Mr, D]
      He_ir : [B, Mi, D]
    输出:
      He_rgb_new, He_ir_new: 同形状
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        # ========== 正弦余弦位置编码：无需可学习参数 ==========
        # 无需定义 nn.Embedding，位置编码在 forward 中动态生成

        # RGB <- IR
        self.q_rgb = nn.Linear(dim, dim, bias=False)
        self.k_ir  = nn.Linear(dim, dim, bias=False)
        self.v_ir  = nn.Linear(dim, dim, bias=False)
        self.o_rgb = nn.Linear(dim, dim, bias=False)

        # IR <- RGB
        self.q_ir  = nn.Linear(dim, dim, bias=False)
        self.k_rgb = nn.Linear(dim, dim, bias=False)
        self.v_rgb = nn.Linear(dim, dim, bias=False)
        self.o_ir  = nn.Linear(dim, dim, bias=False)

    def _generate_sinusoidal_pe(self, length, device):
        """
        生成正弦余弦位置编码
        length: 序列/超边的长度（Mr 或 Mi）
        device: 设备（cpu/gpu）
        return: [length, D]
        """
        # 生成位置索引：[length]
        pos = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
        # 生成维度索引：[D//2]
        dim_idx = torch.arange(0, self.dim, 2, dtype=torch.float32, device=device)
        # 计算分母项：10000^(2i/dim)
        div_term = torch.exp(dim_idx * (-math.log(10000.0) / self.dim))
        
        # 初始化位置编码矩阵：[length, D]
        pe = torch.zeros(length, self.dim, device=device)
        # 偶数维度填正弦
        pe[:, 0::2] = torch.sin(pos * div_term)
        # 奇数维度填余弦（注意处理 dim 为奇数的情况）
        pe[:, 1::2] = torch.cos(pos * div_term)[:,:pe[:, 1::2].shape[1]]
        return pe

    def _split_heads(self, x):
        # x: [B, N, D] -> [B, H, N, Dh]
        B, N, D = x.shape
        return x.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        # x: [B, H, N, Dh] -> [B, N, D]
        B, H, N, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, N, H * Dh)

    def _cross_attn(self, Q, K, V):
        """
        Q: [B, Nq, D], K/V: [B, Nk, D]
        return: [B, Nq, D]
        """
        q = self._split_heads(Q)  # [B,H,Nq,Dh]
        k = self._split_heads(K)  # [B,H,Nk,Dh]
        v = self._split_heads(V)  # [B,H,Nk,Dh]

        attn_logits = torch.matmul(q, k.transpose(-1, -2)) / self.scale  # [B,H,Nq,Nk]
        attn = F.softmax(attn_logits, dim=-1)                            # [B,H,Nq,Nk]
        out = torch.matmul(attn, v)                                      # [B,H,Nq,Dh]
        out = self._merge_heads(out)                                     # [B,Nq,D]
        return out

    def forward(self, He_rgb, He_ir):
        B, Mr, D = He_rgb.shape
        B, Mi, D = He_ir.shape
        device = He_rgb.device

        # ========== 生成并添加正弦余弦位置编码 ==========
        # 1. 生成位置编码：[Mr, D] 和 [Mi, D]
        rgb_pe = self._generate_sinusoidal_pe(Mr, device)  # [Mr, D]
        ir_pe = self._generate_sinusoidal_pe(Mi, device)    # [Mi, D]
        # 2. 扩展到批次维度：[B, Mr, D] 和 [B, Mi, D]
        rgb_pe = rgb_pe.unsqueeze(0).repeat(B, 1, 1)
        ir_pe = ir_pe.unsqueeze(0).repeat(B, 1, 1)
        # 3. 特征 + 位置编码
        He_rgb_with_pos = He_rgb + rgb_pe
        He_ir_with_pos = He_ir + ir_pe

        # -------- RGB <- IR (使用带位置的特征) --------
        Qr = self.q_rgb(He_rgb_with_pos)
        Ki = self.k_ir(He_ir_with_pos)
        Vi = self.v_ir(He_ir_with_pos)
        msg_rgb = self.o_rgb(self._cross_attn(Qr, Ki, Vi))  # [B,Mr,D]

        # -------- IR <- RGB (使用带位置的特征) --------
        Qi = self.q_ir(He_ir_with_pos)
        Kr = self.k_rgb(He_rgb_with_pos)
        Vr = self.v_rgb(He_rgb_with_pos)
        msg_ir = self.o_ir(self._cross_attn(Qi, Kr, Vr))    # [B,Mi,D]

        # 残差更新
        He_rgb_new = He_rgb + msg_rgb
        He_ir_new  = He_ir  + msg_ir
        return He_rgb_new, He_ir_new


#-----------------------------------基于空间注意力的token----------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

# class TokenLearnerV11_PT(nn.Module):
#     """
#     对齐官方 TokenLearnerModuleV11：
#     输入 x: [B,C,H,W]
#     输出 tokens: [B,S,C]，其中 S=num_tokens
#     """
#     def __init__(self, c, num_tokens=8, bottleneck_dim=64, dropout=0.0):
#         super().__init__()
#         self.num_tokens = num_tokens
#         self.ln = nn.LayerNorm(c)
#         self.fc1 = nn.Linear(c, bottleneck_dim)
#         self.fc2 = nn.Linear(bottleneck_dim, num_tokens)
#         self.drop = nn.Dropout(dropout)

#     def forward(self, x, deterministic=True):
#         B, C, H, W = x.shape
#         hw = H * W
#         # [B, hw, C]
#         feat = x.flatten(2).transpose(1, 2)

#         # LayerNorm on channel dim (对齐 Flax 的 LayerNorm)
#         feat_ln = self.ln(feat)

#         # MLP -> [B, hw, S]
#         m = self.fc2(F.gelu(self.fc1(feat_ln)))
#         m = self.drop(m) if not deterministic else m

#         # reshape/transpose -> [B, S, hw]，softmax over hw
#         m = m.transpose(1, 2)  # [B,S,hw]
#         m = F.softmax(m, dim=-1)

#         # einsum: tokens = m @ feat -> [B,S,C]
#         tokens = torch.einsum('bsh,bhc->bsc', m, feat)
#         return tokens


# class TokenFuser_PT(nn.Module):
#     """
#     对齐官方 TokenFuser：
#     输入 tokens: [B,S,C] 与 original: [B,C,H,W]
#     输出 x_fused: [B,C,H,W]（不包含外部 residual 加法的话）
#     """
#     def __init__(self, c, num_tokens=8, bottleneck_dim=64, dropout=0.0, use_norm=True):
#         super().__init__()
#         self.S = num_tokens
#         self.use_norm = use_norm
#         self.ln_tok1 = nn.LayerNorm(c)
#         self.ln_tok2 = nn.LayerNorm(c)
#         self.ln_ori  = nn.LayerNorm(c)

#         # token-wise mixing: Dense(num_tokens) over token axis per channel
#         # 对齐：inputs [B,C,S] -> Linear(S->S) -> [B,C,S]，权重初始化为 0
#         self.mix_linear = nn.Linear(num_tokens, num_tokens)
#         nn.init.zeros_(self.mix_linear.weight)
#         nn.init.zeros_(self.mix_linear.bias)

#         # original -> MLP(out_dim=S) 产生 mix 权重
#         self.fc1 = nn.Linear(c, bottleneck_dim)
#         self.fc2 = nn.Linear(bottleneck_dim, num_tokens)

#         self.drop = nn.Dropout(dropout)

#     def forward(self, tokens, original, deterministic=True):
#         B, C, H, W = original.shape
#         hw = H * W

#         # ---- token mixing ----
#         if self.use_norm:
#             tokens = self.ln_tok1(tokens)
#         t = tokens.transpose(1, 2)          # [B,C,S]
#         t = self.mix_linear(t)              # [B,C,S]
#         tokens = t.transpose(1, 2)          # [B,S,C]
#         if self.use_norm:
#             tokens = self.ln_tok2(tokens)

#         # ---- build spatial mix weights from original ----
#         ori = original.flatten(2).transpose(1, 2)  # [B,hw,C]
#         ori = self.ln_ori(ori)
#         mix = self.fc2(F.gelu(self.fc1(ori)))      # [B,hw,S]
#         mix = torch.sigmoid(mix)

#         # ---- tokens -> spatial ----
#         out = torch.einsum('bsc,bhs->bhc', tokens, mix)  # [B,hw,C]
#         out = self.drop(out) if not deterministic else out
#         out = out.transpose(1, 2).reshape(B, C, H, W)
#         return out


# class BiCrossAttention(nn.Module):
#     """
#     双向跨注意力：RGB<-IR 和 IR<-RGB
#     输入/输出均为 [B,S,C]
#     """
#     def __init__(self, c, heads=4):
#         super().__init__()
#         self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
#         self.ln1 = nn.LayerNorm(c)
#         self.ffn = nn.Sequential(
#             nn.LayerNorm(c),
#             nn.Linear(c, 4*c),
#             nn.GELU(),
#             nn.Linear(4*c, c),
#         )

#     def cross(self, q, kv):
#         qn = self.ln1(q)
#         kvn = self.ln1(kv)
#         out, _ = self.attn(qn, kvn, kvn, need_weights=False)
#         out = out + q
#         out = self.ffn(out) + out
#         return out

#     def forward(self, tok_r, tok_i):
#         tok_r2 = self.cross(tok_r, tok_i)  # RGB <- IR
#         tok_i2 = self.cross(tok_i, tok_r)  # IR  <- RGB
#         return tok_r2, tok_i2


# class CrossModalTokenLearnerFuserBlock(nn.Module):
#     """
#     这就是“跨模态 TokenLearner 融合版”核心块：
#     x_r, x_i -> TL -> bi-cross-attn -> fuser -> +residual
#     """
#     def __init__(self, c, S=8, bottleneck_dim=64, heads=4, dropout=0.0):
#         super().__init__()
#         self.tl_r = TokenLearnerV11_PT(c, S, bottleneck_dim, dropout)
#         self.tl_i = TokenLearnerV11_PT(c, S, bottleneck_dim, dropout)
#         self.bica = BiCrossAttention(c, heads=heads)
#         self.fuser_r = TokenFuser_PT(c, S, bottleneck_dim, dropout, use_norm=True)
#         self.fuser_i = TokenFuser_PT(c, S, bottleneck_dim, dropout, use_norm=True)

#     def forward(self, x):
#         x_r, x_i = x[0],x[1]
#         det = not self.training
#         # residual（对齐官方 EncoderModFuser 里的 residual = x）
#         res_r, res_i = x_r, x_i

#         # 1) TL
#         tok_r = self.tl_r(x_r, deterministic=det)  # [B,S,C]
#         tok_i = self.tl_i(x_i, deterministic=det)  # [B,S,C]

#         # 2) 双向 cross-attn（跨模态信息交换发生在这里）
#         tok_r2, tok_i2 = self.bica(tok_r, tok_i)

#         # 3) TokenFuser 回注
#         x_r2 = self.fuser_r(tok_r2, res_r, deterministic=det)
#         x_i2 = self.fuser_i(tok_i2, res_i, deterministic=det)

#         # 4) residual add（对齐官方：x = x + residual）
#         x_r2 = x_r2 + res_r
#         x_i2 = x_i2 + res_i
#         return torch.cat([x_r2,x_i2], dim=1)
#         return x_r2, x_i2



import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenLearnerV11_PT(nn.Module):
    """
    对齐官方 TokenLearnerModuleV11：MLP实现注意力
    输入 x: [B,C,H,W]
    输出 tokens: [B,S,C]，其中 S=num_tokens
    """
    def __init__(self, c, num_tokens=8, bottleneck_dim=64, dropout=0.0):
        super().__init__()
        self.num_tokens = num_tokens
        self.ln = nn.LayerNorm(c)
        self.fc1 = nn.Linear(c, bottleneck_dim)
        self.fc2 = nn.Linear(bottleneck_dim, num_tokens)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, deterministic=True):
        B, C, H, W = x.shape
        hw = H * W
        feat = x.flatten(2).transpose(1, 2)  # [B, hw, C]
        feat_ln = self.ln(feat)  # 通道维度LayerNorm，对齐Flax官方
        
        # MLP生成空间注意力权重
        m = self.fc2(F.gelu(self.fc1(feat_ln)))  # [B, hw, S]
        m = self.drop(m) if not deterministic else m
        
        # softmax归一化+爱因斯坦求和生成令牌
        m = m.transpose(1, 2)  # [B,S,hw]
        m = F.softmax(m, dim=-1)
        tokens = torch.einsum('bsh,bhc->bsc', m, feat)  # [B,S,C]
        return tokens


class TokenFuser_PT(nn.Module):
    """
    对齐官方 TokenFuser：令牌融合+空间分辨率恢复
    输入 tokens: [B,S,C] 与 original: [B,C,H,W]
    输出 x_fused: [B,C,H,W]（无外部residual加法）
    """
    def __init__(self, c, num_tokens=8, bottleneck_dim=64, dropout=0.0, use_norm=True):
        super().__init__()
        self.S = num_tokens
        self.use_norm = use_norm
        # 层归一化
        self.ln_tok1 = nn.LayerNorm(c)
        self.ln_tok2 = nn.LayerNorm(c)
        self.ln_ori = nn.LayerNorm(c)
        # 令牌级线性混合，权重初始化为0（训练初期无干扰）
        self.mix_linear = nn.Linear(num_tokens, num_tokens)
        nn.init.zeros_(self.mix_linear.weight)
        nn.init.zeros_(self.mix_linear.bias)
        # MLP生成空间-令牌混合权重
        self.fc1 = nn.Linear(c, bottleneck_dim)
        self.fc2 = nn.Linear(bottleneck_dim, num_tokens)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens, original, deterministic=True):
        B, C, H, W = original.shape
        hw = H * W

        # 1. 令牌级特征混合
        if self.use_norm:
            tokens = self.ln_tok1(tokens)
        t = tokens.transpose(1, 2)  # [B,C,S]
        t = self.mix_linear(t)      # [B,C,S]
        tokens = t.transpose(1, 2)  # [B,S,C]
        if self.use_norm:
            tokens = self.ln_tok2(tokens)

        # 2. 从原始特征生成空间-令牌权重
        ori = original.flatten(2).transpose(1, 2)  # [B,hw,C]
        ori = self.ln_ori(ori)
        mix = self.fc2(F.gelu(self.fc1(ori)))      # [B,hw,S]
        mix = torch.sigmoid(mix)  # 权重0~1，控制令牌对空间位置的贡献

        # 3. 令牌特征回注到空间维度
        out = torch.einsum('bsc,bhs->bhc', tokens, mix)  # [B,hw,C]
        out = self.drop(out) if not deterministic else out
        out = out.transpose(1, 2).reshape(B, C, H, W)    # [B,C,H,W]
        return out


class BiCrossAttention(nn.Module):
    """
    双向跨注意力：RGB<-IR 和 IR<-RGB，令牌级信息交互
    输入/输出均为 [B,S,C]
    """
    def __init__(self, c, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(c)
        # 注意力后FFN增强特征表达
        self.ffn = nn.Sequential(
            nn.LayerNorm(c),
            nn.Linear(c, 4*c),
            nn.GELU(),
            nn.Linear(4*c, c),
        )

    def cross(self, q, kv):
        """单方向跨注意力：Q从一个模态，KV从另一个模态"""
        qn = self.ln1(q)
        kvn = self.ln1(kv)
        out, _ = self.attn(qn, kvn, kvn, need_weights=False)
        out = out + q  # 残差连接
        out = self.ffn(out) + out  # FFN残差
        return out

    def forward(self, tok_r, tok_i):
        tok_r2 = self.cross(tok_r, tok_i)  # RGB令牌学习IR的互补信息
        tok_i2 = self.cross(tok_i, tok_r)  # IR令牌学习RGB的互补信息
        return tok_r2, tok_i2


class CrossModalTokenLearnerFuserBlock(nn.Module):
    """
    核心块：RGB-IR跨模态融合 = 双分支TL + 双向跨注意力 + 双分支Fuser + 模态嵌入 + 残差
    输入 x: [x_r, x_i]，均为[B,C,H,W]
    输出: [x_r_fused, x_i_fused]，均为[B,C,H,W]
    """
    def __init__(self, c, S=8, bottleneck_dim=64, heads=4, dropout=0.0):
        super().__init__()
        # 1. 双分支TokenLearner：RGB/IR独立挖掘令牌，避免模态干扰
        self.tl_r = TokenLearnerV11_PT(c, S, bottleneck_dim, dropout)
        self.tl_i = TokenLearnerV11_PT(c, S, bottleneck_dim, dropout)
        # 2. 双向跨注意力：令牌级跨模态信息交互
        self.bica = BiCrossAttentionMinimal(c, heads)
        # 3. 双分支TokenFuser：令牌特征回注到空间维度
        self.fuser_r = TokenFuser_PT(c, S, bottleneck_dim, dropout, use_norm=True)
        self.fuser_i = TokenFuser_PT(c, S, bottleneck_dim, dropout, use_norm=True)
        
        # ========== 核心集成：模态嵌入标识 ==========
        # 模态级嵌入：[1,1,C]，广播适配[B,S,C]，初始化为0（残差特性）
        self.emb_rgb = nn.Parameter(torch.zeros(1, 1, c))  # RGB专属嵌入
        self.emb_ir = nn.Parameter(torch.zeros(1, 1, c))   # IR专属嵌入
        # 可选：小标准差初始化，让模型快速学习模态身份
        nn.init.normal_(self.emb_rgb, std=0.02)
        nn.init.normal_(self.emb_ir, std=0.02)

        # 【可选进阶】令牌级嵌入：为每个令牌设计独立嵌入，精细度更高
        # self.emb_rgb = nn.Parameter(torch.zeros(1, S, c))
        # self.emb_ir = nn.Parameter(torch.zeros(1, S, c))
        # nn.init.normal_(self.emb_rgb, std=0.02)
        # nn.init.normal_(self.emb_ir, std=0.02)

    def forward(self, x):
        x_r, x_i = x[0], x[1]
        det = not self.training  # 训练/推理模式：控制dropout
        res_r, res_i = x_r, x_i  # 残差连接的原始特征

        # 步骤1：双分支TokenLearner生成单模态令牌
        tok_r = self.tl_r(x_r, deterministic=det)  # [B,S,C]
        tok_i = self.tl_i(x_i, deterministic=det)  # [B,S,C]
        
        # 步骤2：模态嵌入标识：为令牌打上「模态身份标签」（核心集成点）
        tok_r = tok_r + self.emb_rgb  # 广播相加：[B,S,C] + [1,1,C]
        tok_i = tok_i + self.emb_ir

        # 步骤3：双向跨注意力：令牌级跨模态信息交互
        tok_r2, tok_i2 = self.bica(tok_r, tok_i)

        # 步骤4：双分支TokenFuser：令牌特征回注到空间维度
        x_r2 = self.fuser_r(tok_r2, res_r, deterministic=det)
        x_i2 = self.fuser_i(tok_i2, res_i, deterministic=det)

        # 步骤5：残差连接：贴合论文设计，避免梯度消失
        x_r_fused = x_r2 + res_r
        x_i_fused = x_i2 + res_i
        return torch.cat([x_r2,x_i2], dim=1)

        # 返回融合后的RGB/IR双分支特征，适配下游多模态任务
        return x_r_fused, x_i_fused















class ExistDeltaHead(nn.Module):
    def __init__(self, D):
        super().__init__()

        in_dim = 2 * D   # rgb + ir

        self.fc = nn.Linear(in_dim, 1)

    def forward(self, he_rgb, he_ir):
        """
        he_rgb, he_ir: [B, M, D]
        return delta: [B, 1] in (0,1)
        """
        # print("he_rgb.shape:",he_rgb.shape)
        # print("he_ir.shape:",he_ir.shape)
        # ================== 修改点 ① ==================
        # 展平，但保留 batch 维
        x1 = torch.mean(he_rgb, dim=1)
        x2 = torch.max(he_ir, dim=1)[0]
        # x1 = torch.flatten(x1, start_dim=1)  # [B, M*D]
        # x2 = torch.flatten(he_ir,  start_dim=1)  # [B, M*D]
        # =============================================

        # ================== 修改点 ② ==================
        # 融合两个模态
        c = torch.cat([x1, x2], dim=1)            # [B, 2*M*D]
        # =============================================

        # ================== 修改点 ③ ==================
        # 线性投影 + sigmoid
        delta_logits=self.fc(c)       # [B, 1]
        # =============================================

        return delta_logits



class FusionModule(nn.Module):
    def __init__(self, C, adjust_channels):
        super().__init__()
        
        self.downsample = nn.AvgPool2d(kernel_size=2)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        if adjust_channels:
            self.conv_out = Conv(4 * C, C, 1)
        else:
            self.conv_out = Conv(3 * C, C, 1)
        
    def forward(self, x):
        x0_ds = self.downsample(x[0])
        x2_up = self.upsample(x[2])
        x_cat = torch.cat([x0_ds, x[1], x2_up], dim=1)
        out = self.conv_out(x_cat)
        return out

class F2SoftHG(nn.Module):
    def __init__(self, c1, c2, n=1, c3k=False, shortcut=False, g=1, e=0.5, adjust_channels=True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 3 * self.c, 1, 1)
        self.cv2 = Conv((4 + n) * self.c, c2, 1) 
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )
        self.fuse = FusionModule(c1, adjust_channels)
        self.softhgbranch1 = SoftHGBlock(embed_dim=self.c, 
                                   num_hyperedges_intra=8, 
                                   num_heads=8,
                                   dropout=0.1)
        self.softhgbranch2 = SoftHGBlock(embed_dim=self.c, 
                                   num_hyperedges_intra=8, 
                                   num_heads=8,
                                   dropout=0.1)
                    
    def forward(self, X):
        x = self.fuse(X)
        y = list(self.cv1(x).chunk(3, 1))
        softhg_out1 = self.softhgbranch1(y[1])
        softhg_out2 = self.softhgbranch2(y[1])
        y.extend(m(y[-1]) for m in self.m)
        y[1] = softhg_out1
        y.append(softhg_out2)
        return self.cv2(torch.cat(y, 1))

class ShapeAlignConv(nn.Module):
    def __init__(self, in_channels, adjust_channels=True):
        super().__init__()
        self.adjust_channels = adjust_channels
        self.downsample = nn.AvgPool2d(kernel_size=2)
        if adjust_channels:
            self.conv = Conv(in_channels, in_channels * 2, 1)
    
    def forward(self, x):
        x = self.downsample(x)
        if self.adjust_channels:
            x = self.conv(x)
        return x

class MergeConv(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = Conv(in_channels * 2, in_channels, 1)
    def forward(self, x):
        x_cat = torch.cat(x, dim=1)
        return self.conv(x_cat)








# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math
# from .conv import Conv
# from .block import C3k, Bottleneck  

# class SoftHyperedgeGeneration(nn.Module):
#     def __init__(self, node_dim, num_hyperedges, num_heads=4, dropout=0.1):
#         super().__init__()
#         self.num_heads = num_heads
#         self.num_hyperedges = num_hyperedges
#         self.head_dim = node_dim // num_heads

#         self.prototype_base = nn.Parameter(torch.Tensor(num_hyperedges, node_dim))
#         nn.init.xavier_uniform_(self.prototype_base)
        
#         self.context_net = nn.Linear(2 * node_dim, num_hyperedges * node_dim)   
#         self.pre_head_proj = nn.Linear(node_dim, node_dim)
        
#         self.dropout = nn.Dropout(dropout)
#         self.scaling = math.sqrt(self.head_dim)

#     def forward(self, X):
#         B, N, D = X.shape

#         avg_context = X.mean(dim=1)           
#         max_context, _ = X.max(dim=1)           
#         context_cat = torch.cat([avg_context, max_context], dim=-1) 
        
#         prototype_offsets = self.context_net(context_cat).view(B, self.num_hyperedges, D) 
#         prototypes = self.prototype_base.unsqueeze(0) + prototype_offsets               
        
#         X_proj = self.pre_head_proj(X)
#         X_heads = X_proj.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
#         proto_heads = prototypes.view(B, self.num_hyperedges, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
#         X_heads_flat = X_heads.reshape(B * self.num_heads, N, self.head_dim)
#         proto_heads_flat = proto_heads.reshape(B * self.num_heads, self.num_hyperedges, self.head_dim).transpose(1, 2)
        
#         logits = torch.bmm(X_heads_flat, proto_heads_flat) / self.scaling  
#         logits = logits.view(B, self.num_heads, N, self.num_hyperedges).mean(dim=1)  
#         logits = self.dropout(logits) 
#         return F.softmax(logits, dim=1)

# class SoftHGNN(nn.Module):
#     def __init__(self, embed_dim, num_hyperedges=16, num_heads=4, dropout=0.1):
#         super().__init__()
#         self.edge_generator = SoftHyperedgeGeneration(embed_dim, num_hyperedges, num_heads, dropout)

#         self.edge_proj = nn.Sequential(
#             nn.Linear(embed_dim, embed_dim ),
#             nn.GELU()
#         )
#         self.node_proj = nn.Sequential(
#             nn.Linear(embed_dim, embed_dim ),
#             nn.GELU()
#         )
        
#     def forward(self, X):
#         A = self.edge_generator(X) 

#         He = torch.bmm(A.transpose(1, 2), X)
#         He = self.edge_proj(He)

#         X_new = torch.bmm(A, He) 
#         X_new = self.node_proj(X_new)
#         return X_new + X

# class SoftHGBlock(nn.Module):
#     def __init__(self, embed_dim, num_hyperedges=16, num_heads=8, dropout=0.1):
#         super().__init__()
#         self.embed_dim = embed_dim
#         self.softhgnn = SoftHGNN(
#             embed_dim=embed_dim,
#             num_hyperedges=num_hyperedges,
#             num_heads=num_heads,
#             dropout=dropout
#         )
        
#     def forward(self, x):
#         B, C, H, W = x.shape
#         tokens = x.flatten(2).transpose(1, 2) 
#         tokens = self.softhgnn(tokens)  
#         x_out = tokens.transpose(1, 2).view(B, C, H, W)
#         return x_out 
        
# class FusionModule(nn.Module):
#     def __init__(self, C, adjust_channels):
#         super().__init__()
        
#         self.downsample = nn.AvgPool2d(kernel_size=2)
#         self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
#         if adjust_channels:
#             self.conv_out = Conv(4 * C, C, 1)
#         else:
#             self.conv_out = Conv(3 * C, C, 1)
        
#     def forward(self, x):
#         x0_ds = self.downsample(x[0])
#         x2_up = self.upsample(x[2])
#         x_cat = torch.cat([x0_ds, x[1], x2_up], dim=1)
#         out = self.conv_out(x_cat)
#         return out

# class F2SoftHG(nn.Module):
#     def __init__(self, c1, c2, n=1, c3k=False, shortcut=False, g=1, e=0.5, adjust_channels=True):
#         super().__init__()
#         self.c = int(c2 * e)
#         self.cv1 = Conv(c1, 3 * self.c, 1, 1)
#         self.cv2 = Conv((4 + n) * self.c, c2, 1) 
#         self.m = nn.ModuleList(
#             C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
#         )
#         self.fuse = FusionModule(c1, adjust_channels)
#         self.softhgbranch1 = SoftHGBlock(embed_dim=self.c, 
#                                    num_hyperedges=8, 
#                                    num_heads=8,
#                                    dropout=0.1)
#         self.softhgbranch2 = SoftHGBlock(embed_dim=self.c, 
#                                    num_hyperedges=8, 
#                                    num_heads=8,
#                                    dropout=0.1)
                    
#     def forward(self, X):
#         x = self.fuse(X)
#         y = list(self.cv1(x).chunk(3, 1))
#         softhg_out1 = self.softhgbranch1(y[1])
#         softhg_out2 = self.softhgbranch2(y[1])
#         y.extend(m(y[-1]) for m in self.m)
#         y[1] = softhg_out1
#         y.append(softhg_out2)
#         return self.cv2(torch.cat(y, 1))

# class ShapeAlignConv(nn.Module):
#     def __init__(self, in_channels, adjust_channels=True):
#         super().__init__()
#         self.adjust_channels = adjust_channels
#         self.downsample = nn.AvgPool2d(kernel_size=2)
#         if adjust_channels:
#             self.conv = Conv(in_channels, in_channels * 2, 1)
    
#     def forward(self, x):
#         x = self.downsample(x)
#         if self.adjust_channels:
#             x = self.conv(x)
#         return x

# class MergeConv(nn.Module):
#     def __init__(self, in_channels):
#         super().__init__()
#         self.conv = Conv(in_channels * 2, in_channels, 1)
#     def forward(self, x):
#         x_cat = torch.cat(x, dim=1)
#         return self.conv(x_cat)