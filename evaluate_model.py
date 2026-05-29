#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kịch bản đánh giá hiệu năng (Evaluation) của mô hình YOLOv8l trên tập test.
Hỗ trợ chạy đánh giá độc lập trước và sau khi huấn luyện lại để so sánh chính xác:
- Precision
- Recall
- mAP50
- mAP50-95
- Độ chính xác của từng lớp (Per-class AP)
- Ma trận nhầm lẫn (Confusion Matrix)
"""

import os
import sys
from ultralytics import YOLO

# ============================================================
# CẤU HÌNH ĐƯỜNG DẪN
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Đường dẫn file yaml cấu hình tập test cần đánh giá (mặc định data.yaml cho 52 lớp biển báo)
YAML_PATH = os.path.join(BASE_DIR, "dataset_yolo", "data.yaml")
if not os.path.exists(YAML_PATH):
    YAML_PATH = os.path.join(BASE_DIR, "dataset_yolo_remapped", "data.yaml")
if not os.path.exists(YAML_PATH):
    YAML_PATH = os.path.join(BASE_DIR, "dataset_yolo", "data_5sign.yaml")

# Checkpoint mô hình cần đánh giá (mặc định ưu tiên data/best.pt)
MODEL_PATH = os.path.join(BASE_DIR, "data", "best.pt")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

def main():
    print("=" * 80)
    print(" BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH YOLOV8 LARGE TRÊN TẬP TEST")
    print("=" * 80)
    print(f" Đường dẫn mô hình: {MODEL_PATH}")
    print(f" Đường dẫn cấu hình test (YAML): {YAML_PATH}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"[LOI] Không tìm thấy tệp trọng số mô hình tại: {MODEL_PATH}")
        sys.exit(1)
        
    if not os.path.exists(YAML_PATH):
        print(f"[LOI] Không tìm thấy tệp YAML cấu hình dữ liệu tại: {YAML_PATH}")
        sys.exit(1)

    # 1. Tải mô hình
    print("[HỆ THỐNG] Đang tải mô hình YOLOv8l...")
    model = YOLO(MODEL_PATH)
    
    # 2. Chạy validation trên tập test
    print("[HỆ THỐNG] Đang tiến hành đánh giá trên tập dữ liệu Test...")
    metrics = model.val(
        data=YAML_PATH,
        split="test",       # Chọn đánh giá riêng trên tập test độc lập
        batch=16,
        imgsz=640,
        device='cpu',
        verbose=True,
        save_json=True,     # Lưu file kết quả JSON
        project=os.path.join(BASE_DIR, "outputs"),
        name="evaluation_results"
    )
    
    # 3. Trích xuất chỉ số chất lượng chính
    print("\n" + "=" * 80)
    print(" BÁO CÁO CÁC CHỈ SỐ CHẤT LƯỢNG CHÍNH (KEY METRICS)")
    print("=" * 80)
    
    # Các số liệu tổng hợp
    mp = metrics.results_dict.get("metrics/precision(B)", 0.0)
    mr = metrics.results_dict.get("metrics/recall(B)", 0.0)
    map50 = metrics.results_dict.get("metrics/mAP50(B)", 0.0)
    map95 = metrics.results_dict.get("metrics/mAP50-95(B)", 0.0)
    
    print(f"🔹 Precision (Độ chính xác dự đoán)   : {mp:.2%}")
    print(f"🔹 Recall (Độ phủ phát hiện)          : {mr:.2%}")
    print(f"🔹 mAP50 (Độ chính xác trung bình)     : {map50:.2%}")
    print(f"🔹 mAP50-95 (Chất lượng bounding box)  : {map95:.2%}")
    
    # 4. Trích xuất chi tiết từng lớp
    print("\n" + "=" * 80)
    print(" CHI TIẾT TỪNG LỚP BIỂN BÁO (PER-CLASS AP50)")
    print("=" * 80)
    
    # Trích xuất an toàn dựa trên danh sách lớp thực tế có trong kết quả val
    for idx, class_id in enumerate(metrics.classes):
        class_name = model.names.get(class_id, f"Lớp {class_id}")
        ap50 = metrics.class_result(idx)[2] # AP50 là phần tử index 2
        print(f"🔸 Lớp {class_id:2d} [{class_name:<45}]: AP50 = {ap50:.2%}")
        
    print("\n" + "=" * 80)
    print(" KẾT QUẢ ĐÃ ĐƯỢC LƯU TRỮ:")
    print(f"   - Ma trận nhầm lẫn (Confusion Matrix) và đồ thị đã lưu tại: {os.path.join(BASE_DIR, 'outputs', 'evaluation_results')}")
    print("=" * 80)

if __name__ == "__main__":
    main()
