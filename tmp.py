# # # # from ultralytics import YOLO

# # # # # 1. 加载预训练模型（以YOLOv8n为例，可替换为v8s/m/l/x或自定义路径）
# # # # model = YOLO('yolov8n.pt')  # 加载官方预训练权重
# # # # # 如果是自定义预训练权重：model = YOLO('path/to/your/best.pt')

# # # # # 2. 查看模型层结构（可选，用于确定要冻结的层）
# # # # print("模型所有层信息：")
# # # # for i, (name, param) in enumerate(model.named_parameters()):
# # # #     print(f"层索引: {i}, 层名称: {name}, 是否可训练: {param.requires_grad}")

# # # # # 3. 冻结指定层的两种常用方式

# # # # # 方式1：按层索引冻结（推荐新手，更直观）
# # # # # 示例：冻结前10层，只训练后面的层
# # # # freeze_layers_index = 10
# # # # for i, (name, param) in enumerate(model.named_parameters()):
# # # #     if i < freeze_layers_index:
# # # #         param.requires_grad = False  # 冻结：设置为不可训练
# # # #     else:
# # # #         param.requires_grad = True   # 解冻：设置为可训练

# # # # # 方式2：按层名称冻结（精准控制）
# # # # # 示例：冻结backbone部分，训练head部分
# # # # freeze_keywords = ['backbone']  # 包含这些关键词的层会被冻结
# # # # for name, param in model.named_parameters():
# # # #     if any(keyword in name for keyword in freeze_keywords):
# # # #         param.requires_grad = False
# # # #     else:
# # # #         param.requires_grad = True

# # # # # 4. 验证冻结效果
# # # # print("\n冻结后的层状态：")
# # # # trainable_params = 0
# # # # total_params = 0
# # # # for name, param in model.named_parameters():
# # # #     total_params += param.numel()
# # # #     if param.requires_grad:
# # # #         trainable_params += param.numel()
# # # #         print(f"可训练层: {name}")
# # # #     else:
# # # #         print(f"已冻结层: {name}")

# # # # print(f"\n总参数数: {total_params:,}")
# # # # print(f"可训练参数数: {trainable_params:,}")
# # # # print(f"冻结参数比例: {1 - trainable_params/total_params:.2%}")

# # # # # 5. 开始训练（冻结后训练示例）
# # # # results = model.train(
# # # #     data='coco8.yaml',  # 替换为你的数据集配置文件
# # # #     epochs=50,
# # # #     batch=16,
# # # #     lr0=0.001,  # 冻结后建议使用更小的学习率
# # # #     device=0,   # 使用GPU训练，CPU设为cpu
# # # #     name='yolov8_freeze_train'
# # # # )

# # import torch
# # import warnings
# # warnings.filterwarnings('ignore')
# # import copy
# # from ultralytics import YOLO
# # from ultralytics.utils.torch_utils import intersect_dicts
# # # def extract_backbone_weights(
# # #     single_modality_weight_path,  # 单模态模型权重路径（RGB/IR）
# # #     target_layers,                # 要提取的yaml层索引（如RGB:[0-10], IR:[0-9]）
# # #     fusion_model_layer_offset=0,  # 融合模型中的层偏移（IR单模态0-9对应融合模型11-20，偏移=11）
# # #     save_path="backbone_weights.pt"  # 保存路径
# # # ):
# # #     """
# # #     从单模态YOLO模型中提取指定yaml层的权重，并映射到融合模型的层索引
    
# # #     Args:
# # #         single_modality_weight_path: 单模态训练的权重文件路径
# # #         target_layers: 单模态模型中要提取的yaml层索引列表（如RGB单模态[0,1,...,10]）
# # #         fusion_model_layer_offset: 融合模型中的层偏移量（IR单模态需设置为11）
# # #         save_path: 提取后的权重保存路径
# # #     """
# # #     # 1. 加载单模态模型
# # #     model_single = YOLO(single_modality_weight_path)
# # #     model = copy.deepcopy(model_single.model)
# # #     model.eval()
    
# # #     # 2. 获取模型参数的state_dict
# # #     state_dict = model.state_dict()
    
# # #     # 3. 筛选指定层的权重（核心：匹配Ultralytics YOLO的参数命名规则）
# # #     # YOLO参数命名格式：model.model.{层索引}.{模块名}.{参数名} 例如：model.model.0.conv.weight
# # #     backbone_weights = {}
# # #     for layer_idx in target_layers:
# # #         # 构建该层的参数key前缀
# # #         layer_key_prefix = f"model.model.{layer_idx}."
        
# # #         # 筛选该层的所有参数
# # #         for k, v in state_dict.items():
# # #             if k.startswith(layer_key_prefix):
# # #                 # 如果需要映射到融合模型的层索引（如IR单模态0→11）
# # #                 if fusion_model_layer_offset > 0:
# # #                     new_k = k.replace(f"model.model.{layer_idx}.", 
# # #                                      f"model.model.{layer_idx + fusion_model_layer_offset}.")
# # #                     backbone_weights[new_k] = v
# # #                 else:
# # #                     backbone_weights[k] = v
    
# # #     # 4. 保存提取的backbone权重
# # #     torch.save({
# # #         "model": backbone_weights,
# # #         "meta": {
# # #             "layers": target_layers,
# # #             "offset": fusion_model_layer_offset,
# # #             "source": single_modality_weight_path
# # #         }
# # #     }, save_path)
    
# # #     print(f"成功提取 {len(backbone_weights)} 个参数")
# # #     print(f"提取的层索引（单模态）: {target_layers}")
# # #     if fusion_model_layer_offset > 0:
# # #         print(f"映射到融合模型层索引: {[x + fusion_model_layer_offset for x in target_layers]}")
# # #     print(f"权重已保存到: {save_path}")
# # #     return backbone_weights

# # # if __name__ == '__main__':
# # #     rgb_weight_path = "/home/zhangquan/clg/yolocmssm2/singleModal/v8n-rgb/weights/best.pt"
# # #     # RGB单模态要提取的层（yaml中的0-10层）
# # #     rgb_target_layers = list(range(11))  # [0,1,...,10]
# # #     # 提取RGB backbone（无偏移，直接对应融合模型0-10层）
# # #     extract_backbone_weights(
# # #         single_modality_weight_path=rgb_weight_path,
# # #         target_layers=rgb_target_layers,
# # #         fusion_model_layer_offset=0,
# # #         save_path="rgb_backbone.pt"
# # #     )


# # #     ir_weight_path = "/home/zhangquan/clg/yolocmssm2/singleModal/v8n-ir5/weights/best.pt"
# # #     # IR单模态要提取的层（yaml中的0-9层）
# # #     ir_target_layers = list(range(10))  # [0,1,...,9]
# # #     # 提取IR backbone（偏移11，对应融合模型11-20层）
# # #     extract_backbone_weights(
# # #         single_modality_weight_path=ir_weight_path,
# # #         target_layers=ir_target_layers,
# # #         fusion_model_layer_offset=11,
# # #         save_path="ir_backbone.pt"
# # #     )
    

# # #     ckpt = torch.load("rgb_backbone.pt", map_location="cpu")
# # #     keys = list(ckpt["model"].keys())

# # #     # 提取所有层号
# # #     layers = set()
# # #     for k in keys:
# # #         # 格式：model.model.10.conv.weight
# # #         if "model.model." in k:
# # #             layer_str = k.split("model.model.")[1].split(".")[0]
# # #             layers.add(int(layer_str))

# # #     print("权重里包含的层：", sorted(list(layers)))

# # # import torch
# # # from ultralytics import YOLO

# # # # 先检查RGB单模态权重的key格式
# # # rgb_weight_path = "/home/zhangquan/clg/yolocmssm2/singleModal/v8n-rgb/weights/best.pt"

# # # # 方式1：直接加载权重文件查看key
# # # ckpt = torch.load(rgb_weight_path, map_location="cpu")
# # # print("=== 权重文件顶层key ===")
# # # print(list(ckpt.keys()))  # 通常是 ['model', 'optimizer', 'train_args', ...]

# # # # 方式2：加载模型后查看state_dict的key
# # # model_single = YOLO(rgb_weight_path)
# # # model = copy.deepcopy(model_single.model)
# # # state_dict = model.state_dict()

# # # # 打印前10个key，看真实命名格式
# # # print("\n=== 模型state_dict前10个key ===")
# # # for i, k in enumerate(list(state_dict.keys())[:10]):
# # #     print(f"{i}: {k}")

# # # -*- coding: utf-8 -*-
# # """
# # 离线合成融合初始化权重 + 层检查脚本
# # 目标：生成一个 fused_init_rgb_ir.pt，训练时只需改 model.load() 的路径即可。

# # 适配你贴的融合yaml层号：
# # - RGB backbone: 0..10（Conv从2开始）
# # - IR  backbone: 11..20（11是SilenceChannel无参，Conv从12开始）
# # - 对齐模块: 21
# # - SPPF: 32
# # - head: 33...

# # 单模态抽取范围默认：2..10（跳过0/1无参、跳过11 SPPF、跳过head）
# # """

# # import os
# # import torch
# # from copy import deepcopy
# # from ultralytics import YOLO
# # from ultralytics.nn.tasks import attempt_load_weights
# # from ultralytics.utils.torch_utils import intersect_dicts


# # # =========================
# # # 0) 你需要修改的路径
# # # =========================
# # FUSE_YAML = "/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v8-RGBT/align_multiscale.yaml"
# # RGB_SINGLE_PT = "/home/zhangquan/clg/yolocmssm2/singleModal/v8n-rgb/weights/best.pt"
# # IR_SINGLE_PT  = "/home/zhangquan/clg/yolocmssm2/singleModal/v8n-ir5/weights/best.pt"
# # OUT_FUSED_PT  = "fused_init_rgb_ir.pt"

# # DEVICE = "cpu"  # 合成权重用cpu即可

# # # 单模态抽取层号范围（按你单模态yaml的backbone：2..10）
# # SRC_START = 2
# # SRC_END   = 10

# # # 融合模型映射起点（严格根据你贴的融合yaml）
# # DST_RGB_START = 2   # RGB分支第一层有参Conv是2
# # DST_IR_START  = 12  # IR分支第一层有参Conv是12（11是SilenceChannel无参）

# # # 是否做“写入前后参数变化”的抽查
# # DO_PARAM_DIFF_CHECK = True

# # # 抽查层：RGB(2,10) + IR(12,20) 的一个代表性参数
# # CHECK_LAYERS = [2, 10, 12, 20]


# # # ============================================================
# # # 1) 工具函数：统计/检查 state_dict 中涉及的层号
# # # ============================================================
# # def collect_layer_ids_from_sd(sd, prefix="model."):
# #     """从 state_dict 的 key 中解析出所有出现的 layer_id（即 model.<id>.xxx）。"""
# #     lids = []
# #     for k in sd.keys():
# #         if not k.startswith(prefix):
# #             continue
# #         parts = k.split(".")
# #         if len(parts) < 3:
# #             continue
# #         try:
# #             lids.append(int(parts[1]))
# #         except:
# #             pass
# #     lids = sorted(set(lids))
# #     return lids


# # def print_layer_id_summary(sd, name):
# #     """打印 state_dict 中出现的层号集合（用于验证抽取/映射是否正确）。"""
# #     lids = collect_layer_ids_from_sd(sd)
# #     print(f"\n[{name}] unique layer_ids = {lids}")
# #     if lids:
# #         print(f"[{name}] min={min(lids)} max={max(lids)} count={len(lids)} total_keys={len(sd)}")
# #     else:
# #         print(f"[{name}] no layer_ids found! total_keys={len(sd)}")


# # # ============================================================
# # # 2) 从单模态模型抽取指定层号区间的权重子集
# # # ============================================================
# # def extract_single_backbone_subsd(single_model, layer_start=2, layer_end=10):
# #     """
# #     从单模态模型（nn.Module）的 state_dict 抽取 key: model.<layer_id>.*，
# #     layer_id 位于 [layer_start, layer_end]。
# #     """
# #     sd = single_model.state_dict()
# #     sub = {}

# #     for k, v in sd.items():
# #         if not k.startswith("model."):
# #             continue
# #         parts = k.split(".")
# #         if len(parts) < 3:
# #             continue
# #         try:
# #             lid = int(parts[1])
# #         except:
# #             continue

# #         # =================== 修改点 A ===================
# #         # 只抽取 [2..10]：
# #         # 原因：0/1无参；11是单模态SPPF(融合分支没有)；head不该迁移
# #         # 作用：避免shape mismatch，且迁移最稳定的Conv/C2f层
# #         if layer_start <= lid <= layer_end:
# #             sub[k] = v
# #         # ===============================================

# #     return sub


# # # ============================================================
# # # 3) 将单模态子集按层号映射到融合模型层号
# # # ============================================================
# # def map_subsd_by_layer_index(sub_sd, src_start, dst_start):
# #     """
# #     将 sub_sd 中的 key 从 model.<src_lid>.xxx 映射到 model.<dst_lid>.xxx
# #     其中：dst_lid = dst_start + (src_lid - src_start)
# #     """
# #     mapped = {}
# #     for k, v in sub_sd.items():
# #         src_lid = int(k.split(".")[1])
# #         dst_lid = dst_start + (src_lid - src_start)

# #         # =================== 修改点 B ===================
# #         # 层号映射替换（与“按yaml层号抽特征图”一致的索引体系）
# #         new_k = k.replace(f"model.{src_lid}.", f"model.{dst_lid}.", 1)
# #         # ===============================================

# #         mapped[new_k] = v
# #     return mapped


# # # ============================================================
# # # 4) 参数变化检查：写入前后 diff_norm 是否显著>0
# # # ============================================================
# # def tensor_l2(t):
# #     return float(torch.norm(t.detach().cpu()).item())


# # def snapshot_sd(model):
# #     """对模型当前 state_dict 做一个 clone 快照，用于前后差异对比。"""
# #     sd = model.state_dict()
# #     return {k: v.clone().cpu() for k, v in sd.items()}


# # def pick_one_param_key_of_layer(sd, layer_id, prefer_contains=("weight",)):
# #     """
# #     从 sd 里找到该层一个代表性参数key（优先包含 'weight'）。
# #     """
# #     prefix = f"model.{layer_id}."
# #     candidates = [k for k in sd.keys() if k.startswith(prefix)]
# #     if not candidates:
# #         return None
# #     for token in prefer_contains:
# #         for k in candidates:
# #             if token in k:
# #                 return k
# #     return candidates[0]


# # def check_layer_param_diff(before_sd, after_sd, layer_id):
# #     k = pick_one_param_key_of_layer(after_sd, layer_id, prefer_contains=("weight", "bias"))
# #     if k is None or k not in before_sd:
# #         print(f"[diff] layer {layer_id}: no comparable param key found")
# #         return
# #     b = before_sd[k]
# #     a = after_sd[k].cpu()
# #     diff = tensor_l2(a - b)
# #     print(f"[diff] layer {layer_id} key={k} | norm_before={tensor_l2(b):.6f} norm_after={tensor_l2(a):.6f} diff_norm={diff:.6f}")


# # # ============================================================
# # # 5) 主流程：加载 -> 抽取 -> 映射 -> 合并 -> 过滤 -> 写入 -> 保存 -> reload验证
# # # ============================================================
# # def main():
# #     print("========== 1) Build fusion model from YAML ==========")
# #     fuse_yolo = YOLO(FUSE_YAML)
# #     fuse_model = fuse_yolo.model.to(DEVICE).eval()

# #     print("Fusion model layers:", len(fuse_model.model))
# #     # 你可以手动确认：fuse_model.model[2], [12] 等是不是 Conv/C2f

# #     if DO_PARAM_DIFF_CHECK:
# #         before = snapshot_sd(fuse_model)

# #     print("\n========== 2) Load two single-modality weights ==========")
# #     # 采用你CAM代码里同款 attempt_load_weights，保证读入格式稳定
# #     rgb_single = attempt_load_weights(RGB_SINGLE_PT, device=DEVICE, inplace=True, fuse=False).eval()
# #     ir_single  = attempt_load_weights(IR_SINGLE_PT,  device=DEVICE, inplace=True, fuse=False).eval()

# #     print("\n========== 3) Extract single backbone sub state_dict (by YAML layer ids) ==========")
# #     rgb_sub = extract_single_backbone_subsd(rgb_single, SRC_START, SRC_END)
# #     ir_sub  = extract_single_backbone_subsd(ir_single,  SRC_START, SRC_END)

# #     print_layer_id_summary(rgb_sub, "RGB_SUB(extracted)")
# #     print_layer_id_summary(ir_sub,  "IR_SUB(extracted)")

# #     # 简单硬检查：确保抽取层号范围正确
# #     rgb_lids = collect_layer_ids_from_sd(rgb_sub)
# #     ir_lids  = collect_layer_ids_from_sd(ir_sub)
# #     if rgb_lids and (min(rgb_lids) < SRC_START or max(rgb_lids) > SRC_END):
# #         print("WARNING: RGB_SUB layer range not within SRC_START..SRC_END")
# #     if ir_lids and (min(ir_lids) < SRC_START or max(ir_lids) > SRC_END):
# #         print("WARNING: IR_SUB layer range not within SRC_START..SRC_END")

# #     print("\n========== 4) Map to fusion model layer indices ==========")
# #     # =================== 修改点 C ===================
# #     # 映射起点严格按你贴的融合yaml：
# #     # RGB: dst_start=2 -> 2..10
# #     # IR : dst_start=12 -> 12..20（因为11是SilenceChannel无参）
# #     rgb_mapped = map_subsd_by_layer_index(rgb_sub, src_start=SRC_START, dst_start=DST_RGB_START)
# #     ir_mapped  = map_subsd_by_layer_index(ir_sub,  src_start=SRC_START, dst_start=DST_IR_START)
# #     # ===============================================

# #     print_layer_id_summary(rgb_mapped, "RGB_MAPPED(to fuse)")
# #     print_layer_id_summary(ir_mapped,  "IR_MAPPED(to fuse)")

# #     print("\n========== 5) Merge + intersect_dicts (filter by existence & shape match) ==========")
# #     merged = {}
# #     merged.update(rgb_mapped)
# #     merged.update(ir_mapped)

# #     # 用 intersect_dicts 过滤掉 fuse_model 不存在或shape不一致的key
# #     fused_sd = fuse_model.state_dict()
# #     merged_filtered = intersect_dicts(merged, fused_sd, exclude=())
# #     print(f"[merge] raw_keys={len(merged)} filtered_keys={len(merged_filtered)}")

# #     # 可以进一步检查过滤后的层号范围是否落在你期望区间
# #     print_layer_id_summary(merged_filtered, "MERGED_FILTERED(keys to load)")

# #     print("\n========== 6) Load merged weights into fusion model ==========")
# #     missing, unexpected = fuse_model.load_state_dict(merged_filtered, strict=False)
# #     print(f"[load_state_dict] missing={len(missing)} unexpected={len(unexpected)}")

# #     # 关键检查：某些关键层参数写入是否发生变化
# #     if DO_PARAM_DIFF_CHECK:
# #         after = snapshot_sd(fuse_model)
# #         print("\n========== 7) Param diff check (before vs after) ==========")
# #         for lid in CHECK_LAYERS:
# #             check_layer_param_diff(before, after, lid)

# #     print("\n========== 8) Save as Ultralytics-loadable ckpt ==========")
# #     os.makedirs(os.path.dirname(OUT_FUSED_PT), exist_ok=True) if os.path.dirname(OUT_FUSED_PT) else None

# #     # =================== 修改点 D ===================
# #     # 保存为 {'model': nn.Module} 格式，model.load() 兼容性最好
# #     ckpt = {"model": deepcopy(fuse_model).cpu().eval()}
# #     # ===============================================

# #     torch.save(ckpt, OUT_FUSED_PT)
# #     print(f"[save] fused init checkpoint saved -> {OUT_FUSED_PT}")

# #     print("\n========== 9) Reload verify (can model.load() read it?) ==========")
# #     # 用同一个融合yaml再实例化一次，测试能否 load
# #     test_yolo = YOLO(FUSE_YAML)
# #     test_yolo.load(OUT_FUSED_PT)  # 若格式不对，这里会报错
# #     print("[reload] OK: YOLO(FUSE_YAML).load(OUT_FUSED_PT) succeeded")

# #     # 可选：对比一两个关键参数，确认 reload 后一致
# #     test_sd = test_yolo.model.state_dict()
# #     key_rgb2 = pick_one_param_key_of_layer(test_sd, 2, prefer_contains=("weight",))
# #     key_ir12 = pick_one_param_key_of_layer(test_sd, 12, prefer_contains=("weight",))
# #     if key_rgb2 and key_rgb2 in ckpt["model"].state_dict():
# #         diff = tensor_l2(test_sd[key_rgb2].cpu() - ckpt["model"].state_dict()[key_rgb2].cpu())
# #         print(f"[reload_check] layer2 key={key_rgb2} diff_norm={diff:.6f}")
# #     if key_ir12 and key_ir12 in ckpt["model"].state_dict():
# #         diff = tensor_l2(test_sd[key_ir12].cpu() - ckpt["model"].state_dict()[key_ir12].cpu())
# #         print(f"[reload_check] layer12 key={key_ir12} diff_norm={diff:.6f}")

# #     print("\nAll done.")


# # if __name__ == "__main__":
# #     main()


# # import os
# # import shutil

# # def copy_files_by_list(txt_file_path, source_dir, target_dir, replace_mapping=None):
# #     """
# #     根据txt文件中的文件名列表，复制对应的jpg和txt文件到目标目录
    
# #     Args:
# #         txt_file_path: hard.txt文件路径
# #         source_dir: 源文件目录（包含jpg和txt文件）
# #         target_dir: 目标目录
# #         replace_mapping: 文件名替换规则字典，如 {'visible': 'infrared'}
# #     """
# #     # 确保目标目录存在，如果不存在则创建
# #     os.makedirs(target_dir, exist_ok=True)
    
# #     # 统计复制的文件数量
# #     copied_count = 0
    
# #     try:
# #         # 读取hard.txt文件中的文件名列表
# #         with open(txt_file_path, 'r', encoding='utf-8') as f:
# #             file_names = [line.strip() for line in f if line.strip()]
        
# #         # 遍历每个文件名，复制对应的jpg和txt文件
# #         for file_name in file_names:
# #             # 如果有替换规则，先替换文件名
# #             processed_name = file_name
# #             if replace_mapping and isinstance(replace_mapping, dict):
# #                 for old_str, new_str in replace_mapping.items():
# #                     processed_name = processed_name.replace(old_str, new_str)
            
# #             # 构建源文件路径（用替换后的名称找源文件）
# #             jpg_source = os.path.join(source_dir, f"{processed_name}.jpg")
# #             txt_source = os.path.join(source_dir, f"{processed_name}.txt")
            
# #             # 构建目标文件路径（用原始名称保存）
# #             jpg_target = os.path.join(target_dir, f"{file_name}.jpg")
# #             txt_target = os.path.join(target_dir, f"{file_name}.txt")
            
# #             # 复制jpg文件（如果存在）
# #             if os.path.exists(jpg_source):
# #                 shutil.copy2(jpg_source, jpg_target)
# #                 copied_count += 1
# #                 print(f"已复制: {jpg_source} -> {jpg_target}")
# #             else:
# #                 print(f"警告: JPG文件不存在 - {jpg_source}")
            
# #             # 复制txt文件（如果存在）
# #             if os.path.exists(txt_source):
# #                 shutil.copy2(txt_source, txt_target)
# #                 copied_count += 1
# #                 print(f"已复制: {txt_source} -> {txt_target}")
# #             else:
# #                 print(f"警告: TXT文件不存在 - {txt_source}")
        
# #         print(f"\n复制完成！总共复制了 {copied_count} 个文件")
        
# #     except Exception as e:
# #         print(f"执行过程中出错: {str(e)}")

# # # 主程序
# # if __name__ == "__main__":
# #     # 配置参数
# #     hard_txt_path = "/home/zhangquan/clg/yolocmssm2/hard.txt"
    
# #     # 处理visible目录（不替换文件名，直接匹配）
# #     visible_source = "/home/zhangquan/clg/Anti-UAV-320-40/visible/test"
# #     visible_target = "/home/zhangquan/clg/yolocmssm2/hard2/visible"
# #     print("开始处理visible文件...")
# #     copy_files_by_list(hard_txt_path, visible_source, visible_target)
    
# #     print("-" * 50)
    
# #     # 处理infrared目录（替换文件名：visible -> infrared）
# #     infrared_source = "/home/zhangquan/clg/Anti-UAV-320-40/infrared/test"
# #     infrared_target = "/home/zhangquan/clg/yolocmssm2/hard2/infrared"
# #     print("开始处理infrared文件（文件名替换 visible -> infrared）...")
# #     copy_files_by_list(hard_txt_path, infrared_source, infrared_target, 
# #                       replace_mapping={'visible': 'infrared'})  # 核心修正点
    
# #     print("\n所有文件处理完成！")


import os
import cv2
import numpy as np

# 定义基础路径
base_dir = "hard2"
# 定义源文件夹和目标文件夹的映射关系
folder_mapping = {
    "infrared": "infraredGT",
    "visible": "visibleGT"
}

# 创建目标目录
for src, dst in folder_mapping.items():
    dst_path = os.path.join(base_dir, dst)
    if not os.path.exists(dst_path):
        os.makedirs(dst_path)
        print(f"创建目录: {dst_path}")

# 样式配置 - 仅保留框的配置
BOX_COLOR = (0, 0, 255)    # 框的颜色：红色 (B, G, R)
BOX_THICKNESS = 2          # 框线粗细：细框（1像素）

def draw_gt_boxes(image_path, label_path, output_path):
    """
    在图片上绘制GT框并保存（仅绘制红色细框，无文字）
    
    参数:
        image_path: 输入图片路径
        label_path: 标签文件路径
        output_path: 输出图片路径
    """
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        print(f"警告: 无法读取图片 {image_path}")
        return
    
    img_h, img_w = img.shape[:2]
    
    # 读取标签文件（处理空文件情况）
    has_boxes = False
    if os.path.exists(label_path):
        with open(label_path, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        
        # 处理每一行标签（YOLO格式: class x_center y_center width height）
        for line in lines:
            has_boxes = True
            parts = line.split()
            if len(parts) < 5:
                print(f"警告: 标签格式错误 {label_path}: {line}")
                continue
            
            # YOLO格式转像素坐标
            x_center = float(parts[1]) * img_w
            y_center = float(parts[2]) * img_h
            width = float(parts[3]) * img_w
            height = float(parts[4]) * img_h
            
            # 计算框的左上角和右下角坐标
            x1 = int(x_center - width / 2)
            y1 = int(y_center - height / 2)
            x2 = int(x_center + width / 2)
            y2 = int(y_center + height / 2)
            
            # 仅绘制红色细矩形框（核心逻辑）
            cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
    
    else:
        print(f"警告: 标签文件不存在 {label_path}")
    
    # 保存绘制后的图片（无论是否有框都保存）
    cv2.imwrite(output_path, img)
    if has_boxes:
        print(f"已保存（含drone框）: {output_path}")
    else:
        print(f"已保存（无框）: {output_path}")

def process_all_images():
    """处理所有文件夹中的图片"""
    for src_folder, dst_folder in folder_mapping.items():
        src_path = os.path.join(base_dir, src_folder)
        dst_path = os.path.join(base_dir, dst_folder)
        
        # 遍历源文件夹中的所有文件
        for filename in os.listdir(src_path):
            # 只处理jpg图片
            if filename.lower().endswith('.jpg'):
                # 构建文件路径
                img_filename = filename
                txt_filename = os.path.splitext(filename)[0] + '.txt'
                
                img_path = os.path.join(src_path, img_filename)
                txt_path = os.path.join(src_path, txt_filename)
                output_img_path = os.path.join(dst_path, img_filename)
                
                # 绘制GT框并保存
                draw_gt_boxes(img_path, txt_path, output_img_path)

if __name__ == "__main__":
    # 检查基础目录是否存在
    if not os.path.exists(base_dir):
        print(f"错误: 基础目录 {base_dir} 不存在")
    else:
        print("开始处理图片...")
        process_all_images()
        print("处理完成！")
# import os

# # 定义目标文件夹路径
# target_dir = "/home/zhangquan/clg/yolocmssm2/hard2/infrared"

# def batch_rename_files():
#     """批量替换文件名中的visible为infrared"""
#     # 检查目录是否存在
#     if not os.path.exists(target_dir):
#         print(f"错误：目录不存在 - {target_dir}")
#         return
    
#     # 统计变量
#     total_files = 0
#     renamed_files = 0
#     skipped_files = 0
    
#     # 遍历目录中的所有文件
#     for filename in os.listdir(target_dir):
#         # 只处理jpg文件（区分大小写，如JPG/jpg）
#         if filename.lower().endswith('.jpg'):
#             total_files += 1
#             # 检查文件名是否包含"visible"
#             if "visible" in filename:
#                 # 替换字段
#                 new_filename = filename.replace("visible", "infrared")
                
#                 # 构建新旧文件的完整路径
#                 old_path = os.path.join(target_dir, filename)
#                 new_path = os.path.join(target_dir, new_filename)
                
#                 # 检查新文件名是否已存在
#                 if os.path.exists(new_path):
#                     print(f"跳过：新文件名已存在 - {new_filename} (原文件：{filename})")
#                     skipped_files += 1
#                     continue
                
#                 # 执行重命名
#                 try:
#                     os.rename(old_path, new_path)
#                     print(f"成功：{filename} → {new_filename}")
#                     renamed_files += 1
#                 except Exception as e:
#                     print(f"失败：重命名 {filename} 出错 - {str(e)}")
#                     skipped_files += 1
#             else:
#                 # 文件名不含visible，跳过
#                 print(f"跳过：{filename} (无visible字段)")
#                 skipped_files += 1
    
#     # 输出统计结果
#     print("\n=== 重命名统计 ===")
#     print(f"总jpg文件数：{total_files}")
#     print(f"成功重命名：{renamed_files}")
#     print(f"跳过/失败：{skipped_files}")

# if __name__ == "__main__":
#     print(f"开始处理目录：{target_dir}")
#     print("-" * 50)
#     batch_rename_files()
#     print("-" * 50)
#     print("处理完成！")



# import os
# import shutil

# # 定义路径
# # 目标文件夹（存放jpg文件，需要复制txt到这里）
# target_dir = "/home/zhangquan/clg/yolocmssm2/hard2/visible"
# # 源文件夹（存放要复制的txt文件）
# src_dir = "/home/zhangquan/clg/Anti-UAV-320-40/visible/test"

# def copy_matching_txt_files():
#     """复制同名txt文件到目标目录"""
#     # 检查目录是否存在
#     if not os.path.exists(target_dir):
#         print(f"错误：目标目录不存在 - {target_dir}")
#         return
#     if not os.path.exists(src_dir):
#         print(f"错误：源目录不存在 - {src_dir}")
#         return
    
#     # 统计变量
#     total_jpg = 0        # 总jpg文件数
#     copied_txt = 0       # 成功复制的txt数
#     missing_txt = 0      # 源目录缺失的txt数
#     copy_failed = 0      # 复制失败的txt数

#     # 遍历目标目录下的所有jpg文件
#     for filename in os.listdir(target_dir):
#         # 只处理jpg文件（兼容大小写：JPG/jpg）
#         if filename.lower().endswith('.jpg'):
#             total_jpg += 1
#             # 提取文件名（不含后缀）
#             file_base = os.path.splitext(filename)[0]
#             # 构建txt文件路径
#             src_txt_path = os.path.join(src_dir, f"{file_base}.txt")
#             target_txt_path = os.path.join(target_dir, f"{file_base}.txt")

#             # 检查源txt文件是否存在
#             if os.path.exists(src_txt_path):
#                 try:
#                     # 复制文件（覆盖已存在的同名文件）
#                     # 如果不想覆盖，可添加判断：if not os.path.exists(target_txt_path):
#                     shutil.copy2(src_txt_path, target_txt_path)
#                     print(f"✅ 成功复制：{file_base}.txt")
#                     copied_txt += 1
#                 except Exception as e:
#                     print(f"❌ 复制失败：{file_base}.txt - {str(e)}")
#                     copy_failed += 1
#             else:
#                 print(f"⚠️  源文件缺失：{src_dir}/{file_base}.txt")
#                 missing_txt += 1

#     # 输出统计结果
#     print("\n" + "="*50)
#     print("📊 复制统计结果")
#     print("="*50)
#     print(f"总JPG文件数：{total_jpg}")
#     print(f"✅ 成功复制TXT：{copied_txt}")
#     print(f"⚠️  源TXT缺失：{missing_txt}")
#     print(f"❌ 复制失败：{copy_failed}")
#     print(f"📌 目标目录：{target_dir}")

# if __name__ == "__main__":
#     print("开始复制同名TXT标签文件...")
#     print(f"源目录：{src_dir}")
#     print(f"目标目录：{target_dir}")
#     print("-"*50)
#     copy_matching_txt_files()
#     print("\n处理完成！")