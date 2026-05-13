import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('/home/zhangquan/clg/YOLOv11-RGBT-master/ultralytics/cfg/models/v8/yolov8.yaml')
    # model.load('yolov8n.pt') # loading pretrain weights
    model.train(data=R'/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/datasets/AntiUAV-rgbt.yaml',
                cache=False,
                imgsz=320,
                epochs=4,
                batch=512,
                close_mosaic=10,
                workers=32,
                # device='1,3,5,7',
                # device='0,1,2,3',
                device='1',
                optimizer='SGD',  # using SGD
                # resume='', # last.pt path
                # amp=False, # close amp
                # fraction=0.2,
                use_simotm="RGB",
                channels=3,
                project='singleModal',
                name='v8n-rgb',
                )