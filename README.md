# Hệ Thống Nhận Diện Biển Báo Giao Thông Việt Nam

### **Thông Tin Đề Tài**
- **Sinh viên thực hiện:** Nguyễn Xuân Vũ (MSSV: 230440)
- **Trường:** Đại học Thái Bình Dương
- **Người hướng dẫn:** TS. Phan Thanh Sơn

---

Hệ thống nhận diện biển báo giao thông đường bộ Việt Nam sử dụng mô hình học sâu **YOLOv8 Large (YOLOv8l)** đạt độ chính xác vượt trội, được huấn luyện và tinh chỉnh tối ưu hóa để tự động hóa quá trình nhận diện và phát hiện các loại biển báo phức tạp trong điều kiện thực tế tại Việt Nam.

---

##  Các Tính Năng Nổi Bật

- **Mô hình học sâu tiên tiến YOLOv8l:** Sử dụng kiến trúc YOLOv8 Large với 43.6 triệu tham số cho phép trích xuất đặc trưng hình ảnh mạnh mẽ, mang lại độ chính xác cực cao và tốc độ nhận diện thời gian thực.
- **Hỗ trợ đầy đủ 52 nhóm biển báo giao thông:** Hệ thống tự động đồng bộ hóa nhãn, ánh xạ chính xác từ mã biển báo quy chuẩn (ví dụ: W.224, P.102, R.303...) sang tên gọi tiếng Việt đầy đủ và chi tiết.
- **Vẽ nhãn Unicode tiếng Việt sắc nét:** Tự động chuyển đổi hiển thị bằng thư viện PIL sử dụng font hệ thống (Arial, Tahoma...) giúp nhãn hiển thị sắc nét có đầy đủ dấu tiếng Việt, chống lỗi ký tự hoặc bể font.
- **Ghi nhật ký tự động (Confusion Analysis):** Lịch sử nhận diện bao gồm tên ảnh, tọa độ bounding box, ảnh cắt và phân tích phân loại đều được lưu trữ tự động vào tệp CSV `outputs/debug/prediction_log.csv` để phục vụ cho việc kiểm tra và đánh giá sau này.

---

##  Cấu Trúc Thư Mục Dự Án

```text
Do_An TTNT/
├── data/
│   ├── best.pt                # Checkpoint mô hình YOLOv8l (52 lớp) đã huấn luyện
│   └── regression_test.jpg    # Hình ảnh thực tế phục vụ kiểm thử
├── dataset_yolo/              # Thư mục chứa tập dữ liệu ảnh mẫu
├── outputs/
│   └── debug/
│       ├── crops/             # Lưu trữ ảnh cắt vùng biển báo để phân tích sâu
│       ├── annotated/         # Lưu ảnh kết quả đã được vẽ nhãn Unicode
│       └── prediction_log.csv # Tệp nhật ký chẩn đoán lỗi tự động
├── .env                       # Cấu hình môi trường
├── README.md                  # Hướng dẫn sử dụng hệ thống
├── evaluate_model.py          # Script đánh giá hiệu năng mô hình
└── gradio_app.py              # File chạy ứng dụng giao diện chính (Gradio)
```

---

##  Hướng Dẫn Cài Đặt & Sử Dụng

### 1. Yêu Cầu Hệ Thống

- Hệ điều hành: Windows / Linux / macOS
- Phiên bản Python: Python 3.8 trở lên
- Các thư viện cốt lõi: `ultralytics`, `gradio`, `pillow`, `opencv-python`, `numpy`, `pyyaml`, `python-dotenv`

### 2. Cài Đặt Thư Viện

Mở Terminal tại thư mục dự án và chạy lệnh sau để cài đặt các thư viện cần thiết:

```bash
pip install -r requirements.txt
```
*(Nếu chưa có file `requirements.txt`, bạn có thể cài đặt trực tiếp các thư viện sau:)*
```bash
pip install ultralytics gradio pillow opencv-python numpy pyyaml python-dotenv
```

### 3. Khởi Chạy Ứng Dụng

Chạy file `gradio_app.py` để khởi động giao diện web cục bộ:

```bash
python gradio_app.py
```

Sau khi ứng dụng khởi chạy thành công, mở trình duyệt và truy cập địa chỉ:
```text
http://127.0.0.1:7861
```

---

## 🖥️ Hướng Dẫn Sử Dụng Giao Diện

Hệ thống cung cấp 3 Tab làm việc chính phục vụ mọi nhu cầu:

1. **Upload ảnh / Chụp Camera:** Cho phép tải ảnh thực tế lên từ máy tính hoặc sử dụng webcam để nhận diện thời gian thực.
2. **Kiểm thử (Regression Test):** Ca kiểm thử tích hợp ảnh chứa các biển báo phức tạp thực tế để đánh giá khả năng định vị chính xác và độ nhạy của mô hình YOLOv8l.
3. **Phân tích từ Dataset:** Duyệt qua hàng trăm ảnh mẫu có sẵn trong tập dữ liệu (test, val, train) để đánh giá nhanh hiệu quả nhận diện của mô hình.

---

*Hệ thống được thiết kế tối ưu hóa cho mục đích học tập, nghiên cứu và vận hành thực tế.*
