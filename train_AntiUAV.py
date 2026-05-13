# import os
# # os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
# os.environ["CUDA_VISIBLE_DEVICES"] = "0" 
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO,RTDETR
from ultralytics import settings
settings.update({"mlflow": False})


if __name__ == '__main__':
    model = YOLO("ultralytics/cfg/models/v8-RGBT/align_multiscale_hg.yaml")
    # model.load("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/512batch-align025051_001001001-3204/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/512batch-hgs0.9-320/weights/best.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v8-RGBT/align.yaml")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v8-RGBT/align_multiscale.yaml")
    # model.load("/home/zhangquan/clg/yolocmssm2/fused_init_rgb_ir.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v8-RGBT/hg.yaml")
    # model.load("/home/zhangquan/clg/yolocmssm2/fused_init_rgb_ir.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v8-RGBT/align_multiscale_spatialmap_crossattn.yaml")
    #   
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v8-RGBT/spatialmap_crossatrn.yaml")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v8-RGBT/DEYOLO.yaml")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v8-RGBT/ADCNet.yaml")
    # model = YOLO("ultralytics/cfg/models/v8-RGBT/yolov8-RGBT-midfusion.yaml")
    # model.load("/home/zhangquan/clg/yolocmssm2/fused_init_rgb_ir.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v5-RGBT/ICAfusion.yaml")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/multiScale-affine111-6yolov8-RGBT-midfusion4batch/weights/last.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/runs/AntiUAV/150epoch-yolo12-hg84-affine1-localoffset02-fairε05ball-noval/weights/last.pt")
    # model = YOLO("/home/zhangquan/clg/yolocmssm2/ultralytics/cfg/models/v5/yolov5s.yaml")
    model.train(data=R'ultralytics/cfg/datasets/AntiUAV-rgbt.yaml', 
                imgsz=320,
                epochs=200,
                batch=64,
                workers=64,
                # device='0,3,5,7',
                # device='3,5,6,7',
                device='0,1',
                # device='1',
                # device='5,7',
                # device='6,7',
                # device='0,1,2,3',
                # device='4,5,6,7',
                # device='0,1,2,3,4,5,6,7',
                # device='4',
                # device='1,2,3,4',
                # device='1,3,4,5',
                # device='1,2',
                # device='2,3',
                # device='3,4,5,6',
                # device='6',
                channels=6,  #
                project='runs/AntiUAV',
                # name='512batch-hgm0.5-320',
                name='512batch-MEHs0.9-320',
                amp=True,
                optimizer='SGD',  # using SGD
                resume=True,
                pairs_rgb_ir=['visible','infrared'],
                use_simotm="RGBRGB6C",
                single_cls=True,  
                # augment=False,
                # mosaic=0,
                # offset=1,
                rgbcenter=1,
                # uav_exist=1,
                # close_mosaic=30,
                # freeze=11,#!!!!!!
                # freeze=[22],
                )
