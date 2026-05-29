#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kịch bản huấn luyện YOLOv8 Large (YOLOv8l) trên Kaggle với TOÀN BỘ TẬP DỮ LIỆU gốc.
Kịch bản được thiết lập tối ưu hóa cao độ để học sâu tất cả các lớp biển báo giao thông Việt Nam.
"""

import os
from ultralytics import YOLO

def main():
    print("=" * 80)
    print(" BẮT ĐẦU TRAINING YOLOv8 LARGE TRÊN KAGGLE VỚI TOÀN BỘ DATASET GỐC")
    print("=" * 80)

    # 1. Khởi tạo mô hình YOLOv8l pre-trained gốc từ ultralytics
    # YOLOv8l có 43.6M tham số, cực kỳ mạnh mẽ để học tất cả các biển báo phức tạp
    print("[1/3] Đang nạp mô hình YOLOv8l gốc...")
    model = YOLO("yolov8l.pt")

    # 2. Định nghĩa đường dẫn file data.yaml của bộ dữ liệu gốc trên Kaggle
    # LƯU Ý: Khi bạn upload dataset lên Kaggle, hãy thay thế đường dẫn này 
    # cho khớp với đường dẫn thực tế trong thư mục /kaggle/input/
    DATA_YAML_PATH = "/kaggle/input/vietnamese-traffic-signs/data.yaml" 
    
    print(f"[2/3] Cấu hình đường dẫn dữ liệu: {DATA_YAML_PATH}")
    if not os.path.exists(DATA_YAML_PATH):
        print(f" Cảnh báo: Chưa tìm thấy file yaml tại {DATA_YAML_PATH}.")
        print(" Hãy chắc chắn rằng bạn sẽ điều chỉnh đường dẫn này chính xác trên Kaggle Notebook của bạn.")

    # 3. Kích hoạt huấn luyện với cấu hình tối ưu nhất
    print("[3/3] Bắt đầu quá trình huấn luyện...")
    results = model.train(
        data=DATA_YAML_PATH,
        epochs=100,             # Huấn luyện 80-100 epochs để mô hình hội tụ tốt trên tất cả các lớp
        imgsz=640,              # Kích thước ảnh tiêu chuẩn
        batch=16,               # Batch size tối ưu tránh tràn bộ nhớ GPU Kaggle
        device=[0, 1] if os.environ.get("KAGGLE_CONTAINER_NAME") else 0, # Tự động dùng song song dual GPU T4 trên Kaggle
        workers=8,              # Tăng tốc độ load dữ liệu bằng đa nhân CPU
        save=True,              # Luôn lưu checkpoint tốt nhất
        project="vietnam_traffic_signs_full",
        name="yolov8l_full_model",
        
        # --- CÁC KỸ THUẬT TĂNG CƯỜNG DỮ LIỆU ĐẶC THÙ CHO BIỂN BÁO ---
        mosaic=1.0,             # Kỹ thuật ghép 4 ảnh để học bối cảnh đường phố nhỏ/lớn cực mạnh
        mixup=0.15,             # Trộn lẫn các ảnh để mô hình nhận diện tốt ngay cả khi biển báo bị che khuất
        degrees=10.0,           # Xoay nhẹ góc ảnh (mô phỏng camera hành trình bị nghiêng)
        perspective=0.0001,     # Biến dạng góc nhìn 3D (mô phỏng biển báo bị chụp chéo góc, lệch hướng)
        lr0=0.01,               # Tốc độ học ban đầu chuẩn
        optimizer="SGD",        # Sử dụng SGD để tối ưu hóa tốt hơn trên nhiều lớp
        val=True                # Vừa học vừa kiểm định chất lượng cuối mỗi epoch
    )
    
    print("\n" + "=" * 80)
    print(" QUÁ TRÌNH HUẤN LUYỆN HOÀN TẤT MỸ MÃN!")
    print(" Hãy tải file 'best.pt' tốt nhất từ thư mục output về máy tính của bạn,")
    print("   chép đè vào thư mục 'data/' của dự án và chạy gradio_app.py để tận hưởng kết quả!")
    print("=" * 80)

if __name__ == "__main__":
    main()
