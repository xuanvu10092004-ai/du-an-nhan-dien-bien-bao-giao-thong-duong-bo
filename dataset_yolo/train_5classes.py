#!/usr/bin/env python3
"""
Training script cho YOLOv8s với 5 classes traffic sign
"""

from ultralytics import YOLO
import os

# Path dataset
dataset_path = r"c:\Users\TUF Gaming\Downloads\Do_An TTNT\dataset_yolo"
yaml_path = os.path.join(dataset_path, "data_5classes.yaml")

# Kiểm tra file
if not os.path.exists(yaml_path):
    print(f" Không tìm thấy {yaml_path}")
    exit(1)

print("=" * 70)
print("TRAINING YOLOv8s - 5 TRAFFIC SIGN CLASSES")
print("=" * 70)
print(f"Dataset: {yaml_path}")
print(f"Model: YOLOv8s (Small)")
print(f"Epochs: 200")
print(f"Batch size: 32")

# Load model YOLOv8s (nhỏ hơn YOLOv8m → phù hợp với dữ liệu ít)
model = YOLO('yolov8s.pt')

# Training
results = model.train(
    data=yaml_path,
    epochs=200,
    imgsz=640,
    batch=32,
    patience=30,
    device=0,
    
    # Learning rate
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    # Warmup
    warmup_epochs=10,
    warmup_momentum=0.8,
    
    # Augmentation (tăng cường)
    augment=True,
    mosaic=1.0,
    mixup=0.2,
    copy_paste=0.1,
    erasing=0.3,
    
    # Color augmentation
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    
    # Geometric augmentation
    degrees=15,
    translate=0.15,
    scale=0.6,
    flipud=0.5,
    fliplr=0.5,
    
    # EfficientDet
    close_mosaic=20,
    
    # Output
    project="runs/detect/5classes",
    name="yolov8s_200epochs",
    save=True,
    save_period=10,
    exist_ok=True,
    verbose=True
)

print("\n" + "=" * 70)
print("✓ TRAINING HOÀN THÀNH")
print("=" * 70)
print(f"Model: runs/detect/5classes/yolov8s_200epochs/weights/best.pt")
