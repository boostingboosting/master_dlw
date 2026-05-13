import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO,RTDETR

if __name__ == '__main__':

    '''
        source 为图像的最终目录,需要和train/val目录一致，且需要包含visible字段，visible同级目录下存在infrared目录，原理是将visible替换为infrared，加载双光谱数据
        
        "source" refers to the final directory for the images.
        The source needs to be in the same directory as the train/val directories, and it must contain the "visible" field. 
        There is an "infrared" directory at the same level as the "visible" directory. 
        The principle is to replace "visible" with "infrared" and load the dual-spectrum data.
    '''
    # model = RTDETR(r"/home/zhangquan/clg/yolocmssm2/sigleModal/rtdetr-resnet50/weights/best.pt") # select your model.pt path
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/512batch-align+hg0.9-320/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/sigleModal/hyper-yolo2/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/sigleModal/yolov8s/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/sigleModal/yolov5s/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/sigleModal/softHGNN4/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/200epoch-DEYOLOs-512batch/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/ICAfusion/weights/best.pt")
    model = YOLO("/home/zhangquan/clg/yolocmssm2/sigleModal/yolo13s/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/512batch-hgs0.5-3202/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/512batch-yolov8s-RGBT-midfusion2/weights/best.pt")
    model.predict(
                  source=r'/home/zhangquan/clg/yolocmssm2/hard/visible',
                #   source=r'/home/zhangquan/clg/yolocmssm2/hard/infrared',
                  # source=r'/home/zhangquan/clg/Anti-UAV-320-40/visible/test',
                  # source=r'/home/zhangquan/clg/Anti-UAV-320-40/infrared/test',
                #   source=r'/home/zhangquan/clg/yolocmssm2/hard2/infrared',
                  # source=r'/home/zhangquan/clg/yolocmssm2/hard2/visible',
                  imgsz=320,
                  project='runs/detect/yolov8s-RGBT',
                  name='exp',
                  show=False,
                  save_frames=True,
                  # use_simotm="RGBRGB6C",
                  # channels=6,
                  channels=3,
                  use_simotm="RGB",
                  save=True,
                  # conf=0.2,
                  visualize=False, # visualize model features maps
                  device='0',
                  single_cls=True,
                )

# from ultralytics import YOLO

# # 1. 加载训练好的权重文件
# model = YOLO("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/200epoch-hg0.5-freq0chuan-gt/weights/best.pt")  # 替换为你的权重路径

# # 2. 执行测试集测试（关键：指定 split="test"）
# results = model.val(
#     data="/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/datasets/AntiUAV-rgbt.yaml",  # 数据集配置文件
#     split="val",           # 明确使用测试集
#     save=True,              # 保存可视化结果（默认True）
#     save_txt=True,          # 保存每个样本的预测结果到txt（可选）
#     save_conf=True,          # 保存预测置信度（可选）
#     visualize=True,
#     channels=6,
#     pairs_rgb_ir=['visible','infrared'],
#     use_simotm="RGBRGB6C",
# )

# # 3. 打印测试集核心指标（按需获取）
# print("测试集 mAP50-95:", results.box.map)       # 目标检测：mAP50-95
# print("测试集 mAP50:", results.box.map50)         # 目标检测：mAP50
# print("测试集 mAP75:", results.box.map75)         # 目标检测：mAP75
# print("各类别精度:", results.box.ap_classwise)    # 每个类别的AP指标
# print("测试集图片数量:", results.dataset.n)       # 测试集样本总数