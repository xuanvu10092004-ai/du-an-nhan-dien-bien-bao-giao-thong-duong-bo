#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kịch bản huấn luyện YOLOv8 Large (YOLOv8l) tối ưu hóa trên Kaggle.
Sử dụng tập dữ liệu 5 lớp biển báo đã remap nhãn sang dạng Compact (0-4).

Hướng dẫn chạy trên Kaggle:
1. Nén thư mục dataset_yolo_remapped và upload lên Kaggle Dataset.
2. Tạo một Notebook với GPU P100 hoặc T4 x2.
3. Tạo file data_5sign.yaml trỏ đúng đường dẫn thực tế trên Kaggle.
4. Chạy kịch bản này để tiến hành huấn luyện.
"""

import os
from ultralytics import YOLO

# ============================================================
# CẤU HÌNH ĐƯỜNG DẪN TRÊN KAGGLE
# ============================================================

# Khai báo đường dẫn file cấu hình YAML trên Kaggle
# Ví dụ: '/kaggle/input/vietnam-traffic-signs-remapped/data_5sign.yaml'
# Vui lòng điều chỉnh đường dẫn này cho khớp với cấu hình Dataset của bạn trên Kaggle
YAML_PATH = "/kaggle/working/data_5sign.yaml"

# Thư mục ghi kết quả của Kaggle (đảm bảo ghi được và không bị mất sau khi đóng session)
OUTPUT_DIR = "/kaggle/working/runs/detect/yolov8l_5sign"

print("=" * 80)
print(" BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN YOLOV8 LARGE (YOLOv8l)")
print("   5 LỚP BIỂN BÁO GIAO THÔNG VIỆT NAM (COMPACT IDs 0-4)")
print("=" * 80)
print(f" File cấu hình dữ liệu (YAML): {YAML_PATH}")
print(f" Thư mục lưu kết quả: {OUTPUT_DIR}")

# ============================================================
# TẢI BASE MODEL YOLOV8 LARGE PRE-TRAINED
# ============================================================
# Sử dụng pre-trained weights từ COCO để tận dụng Transfer Learning tốt nhất
print("[HỆ THỐNG] Đang tải mô hình YOLOv8l pre-trained...")
model = YOLO("yolov8l.pt")

# ============================================================
# THIẾT LẬP HUẤN LUYỆN VỚI AUGMENTATION NÂNG CAO CHO BIỂN BÁO
# ============================================================
# Các tham số tăng cường dữ liệu được thiết kế đặc thù cho điều kiện đường phố Việt Nam:
# - Thay đổi độ sáng, độ tương phản (hsv_v, hsv_s) để chống lóa/thiếu sáng.
# - Xoay nhẹ (degrees) và biến đổi góc nhìn (perspective) mô phỏng góc chụp nghiêng của camera.
# - Sử dụng Mosaic và Mixup giúp phát hiện các biển báo kích thước nhỏ từ xa.

print("[HỆ THỐNG] Khởi chạy quá trình huấn luyện với tham số tối ưu...")
results = model.train(
    # Cấu hình cơ bản
    data=YAML_PATH,
    epochs=150,             # Số epoch khuyến nghị để đạt mAP >= 80%
    imgsz=640,              # Kích thước ảnh đầu vào chuẩn
    batch=16,               # Tự động điều chỉnh theo dung lượng VRAM của GPU Kaggle (thường là 16 cho L)
    patience=30,            # Tự động dừng sớm nếu chỉ số mAP không cải thiện sau 30 epoch
    device=0,               # Chạy trên GPU đầu tiên
    
    # Bộ tối ưu hóa & Tốc độ học (Optimizer & Learning Rate)
    optimizer="SGD",        # Sử dụng SGD cho độ ổn định hội tụ cao trên tập dữ liệu tùy chỉnh
    lr0=0.01,               # Tốc độ học ban đầu
    lrf=0.01,               # Hệ số suy giảm tốc độ học cuối cùng
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=5,        # 5 epoch khởi động để ổn định gradients
    
    # ── TĂNG CƯỜNG DỮ LIỆU ĐẶC THÙ (ADVANCED AUGMENTATION) ──
    augment=True,
    mosaic=1.0,             # Ghép 4 ảnh ngẫu nhiên giúp phát hiện biển báo nhỏ cực tốt
    mixup=0.15,             # Trộn ảnh tăng độ đa dạng bối cảnh
    copy_paste=0.1,         # Sao chép biển báo đè lên bối cảnh khác
    erasing=0.2,            # Xóa một phần nhỏ để giả lập biển báo bị che khuất một phần
    
    # Biến đổi màu sắc & ánh sáng (Chống lóa nắng, mưa, ban đêm)
    hsv_h=0.015,            # Dịch chuyển tông màu nhẹ
    hsv_s=0.6,              # Thay đổi độ bão hòa màu
    hsv_v=0.3,              # Thay đổi độ sáng/tương phản
    
    # Biến đổi hình học (Giả lập góc nhìn camera hành trình nghiêng, rung lắc)
    degrees=10.0,           # Xoay ảnh tối đa 10 độ
    translate=0.1,          # Dịch chuyển ảnh
    scale=0.5,              # Thay đổi tỉ lệ zoom biển báo
    shear=2.0,              # Cắt xiên ảnh nhẹ
    perspective=0.0005,     # Thay đổi góc nhìn phối cảnh 3D
    flipud=0.0,             # KHÔNG lật ảnh dọc (biển báo lật ngược sẽ mất ý nghĩa)
    fliplr=0.5,             # Lật ảnh ngang 50% (đối với một số biển báo đối xứng hoặc bối cảnh chung)
    
    # Đóng mosaic ở 10 epoch cuối để tinh chỉnh độ chính xác của bounding box
    close_mosaic=10,
    
    # Cấu hình lưu trữ đầu ra
    project=os.path.dirname(OUTPUT_DIR),
    name=os.path.basename(OUTPUT_DIR),
    save=True,              # Lưu checkpoint
    save_period=5,          # Lưu checkpoint mỗi 5 epoch
    exist_ok=True,
    verbose=True
)

print("\n" + "=" * 80)
print(" QUÁ TRÌNH HUẤN LUYỆN TRÊN KAGGLE ĐÃ HOÀN THÀNH!")
print(f"   Trọng số mô hình tốt nhất (Best weights) được lưu tại: {OUTPUT_DIR}/weights/best.pt")
print(f"   Trọng số mô hình cuối cùng (Last weights) được lưu tại: {OUTPUT_DIR}/weights/last.pt")
print(f"   Vui lòng tải file best.pt về máy local và chép đè vào thư mục 'data/' của dự án.")
print("=" * 80)
