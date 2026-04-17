# -*- coding: utf-8 -*-

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    
    model = YOLO(model=r'/root/ultralytics/cfg/models/11/custom_yolo11s.yaml')
    model.train(data=r'/root/ultralytics/data/encodedata.yaml',
                imgsz=800,
                epochs=300,
                batch=16,
                lr0=0.005,
                lrf=0.01,
                workers=8,
                device='0',
                optimizer='SGD',
                weight_decay=0.001,
                close_mosaic=200,
                mosaic=0.9,
                augment=True,
                hsv_h=0.03,
                hsv_s=0.8,
                hsv_v=0.4,
                resume=True,
                project='runs/train',
                name='exp20251030-',
                single_cls=False,
                cache='disk',
                )
