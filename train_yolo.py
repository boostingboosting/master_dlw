# import os
# # os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
# os.environ["CUDA_VISIBLE_DEVICES"] = "0" 
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO,RTDETR
from ultralytics import settings
settings.update({"mlflow": False})


if __name__ == '__main__':
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/13/yolo13x.yaml")
    # model = RTDETR("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/rt-detr/rtdetr-resnet50-antiuav.yaml")
    # model = RTDETR("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/200epoch-rtdetr-resnet502/weights/last.pt")
    model = YOLO("/home/zhangquan/clg/YOLOv11-RGBT-master/ultralytics/cfg/models/v8/yolov8.yaml")
    model.train(data=R'ultralytics/cfg/datasets/AntiUAV-rgbt.yaml', 
                imgsz=320,
                epochs=200,
                batch=4,
                workers=32,
                device='1,3,4,5',
                channels=3,  #
                project='runs/AntiUAV',
                name='yolov5s',
                amp=True,
                optimizer='SGD',  # using SGD
                resume=True,
                pairs_rgb_ir=['visible','infrared'],
                use_simotm="RGB",
                single_cls=True,
                # fliplr=0,
                )
                
