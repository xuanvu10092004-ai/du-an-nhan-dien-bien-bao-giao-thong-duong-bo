# BÁO CÁO ĐỀ TÀI: HỆ THỐNG NHẬN DIỆN BIỂN BÁO GIAO THÔNG ĐƯỜNG BỘ VIỆT NAM

### **Thông Tin Sinh Viên & Người Hướng Dẫn**
- **Sinh viên thực hiện:** Nguyễn Xuân Vũ
- **Mã số sinh viên (MSSV):** 230440
- **Trường:** Đại học Thái Bình Dương
- **Người hướng dẫn:** TS. Phan Thanh Sơn

---

## 1. Giới Thiệu Đề Tài
Nhận diện biển báo giao thông là một trong những bài toán cốt lõi của các hệ thống giao thông thông minh (ITS) và xe tự hành. Trong môi trường thực tế tại Việt Nam, việc nhận diện biển báo gặp nhiều thách thức lớn:
- Thời tiết thay đổi, ánh sáng không đồng đều (nắng gắt, bóng râm, ban đêm).
- Biển báo bị mờ, rung, che khuất một phần hoặc bị nghiêng góc chụp.
- Một số biển báo có hình dáng và thiết kế khá tương đồng dễ gây nhầm lẫn đối với các mô hình học máy truyền thống (ví dụ: Biển báo cấm dừng đỗ vs. Biển cấm đỗ, Bến xe buýt vs. các chỉ dẫn hình chữ nhật xanh khác).

Để giải quyết triệt để vấn đề này, đề tài xây dựng **Hệ thống nhận diện biển báo giao thông đường bộ Việt Nam cải tiến**, sử dụng sức mạnh phát hiện và phân loại vật thể cực nhanh, chính xác của mô hình học sâu **YOLOv8 Large (YOLOv8l)** cùng quy trình hậu xử lý tối ưu hóa hiển thị.

---

## 2. Mô Hình Phát Hiện Và Nhận Diện Vật Thể YOLOv8l
Hệ thống sử dụng mô hình học sâu tiên tiến **YOLOv8 Large (YOLOv8l)** được huấn luyện trên tập dữ liệu biển báo giao thông đường bộ Việt Nam gồm **52 lớp đối tượng** (các mã hiệu chuẩn theo Luật Giao thông đường bộ như W.224, P.102, R.303...).

### Thông số mô hình:
- **Kiến trúc:** YOLOv8l (Large) với số lượng tham số lớn khoảng **43.6 triệu tham số**, cung cấp khả năng trích xuất đặc trưng hình ảnh mạnh mẽ và chính xác vượt trội so với các phiên bản gọn nhẹ như Nano hoặc Medium.
- **Tập dữ liệu huấn luyện:** Gồm hàng nghìn hình ảnh chất lượng cao được phân chia thành các tập huấn luyện (train), kiểm thử (test) và xác thực (val).
- **Kết quả:** Mô hình cho khả năng khoanh vùng bounding box cực kỳ nhạy bén, xác định chính xác vị trí và phân loại chính xác các biển báo giao thông trên các khung hình phức tạp.

---

## 3. Quy Trình Xử Lý Ảnh Và Nhận Diện Tự Động (Pipeline Architecture)
Điểm cải tiến đột phá của đề tài là việc tích hợp **Quy trình định vị và nhận diện đặc trưng tự động** dựa trên mô hình YOLOv8l kết hợp phương pháp hậu xử lý tối ưu hóa trực quan, giúp khắc phục hoàn toàn điểm yếu của các mô hình nhận diện thô thông thường:

```text
[Hình ảnh đầu vào] 
        │
        ▼
┌─────────────────────────────────┐
│     YOLOv8l DEEP DETECTOR       │  --> Quét toàn cảnh, phát hiện và phân loại biển báo
└────────────────┬────────────────┘
                 │
                 ▼ (Tự động trích xuất vùng ảnh quan tâm ROI để lưu trữ chẩn đoán)
┌─────────────────────────────────┐
│ BỘ XỬ LÝ PIL & HIỂN THỊ UNICODE │  --> Vẽ BBox, gán nhãn Unicode tiếng Việt sắc nét
└────────────────┬────────────────┘
                 │
                 ▼
[Kết quả hiển thị chính xác cho người dùng]
```

### Chi tiết quy trình xử lý của hệ thống:
*   **Bước 1 - Nhận diện và Định vị (YOLOv8l):** Đóng vai trò là bộ định vị vùng quan tâm (Region of Interest - ROI) cực nhanh và phân loại đối tượng trực tiếp. YOLOv8l quét toàn bộ khung hình, xác định tọa độ Bounding Box và đưa ra dự đoán lớp chuẩn xác kèm theo độ tự tin tương ứng.
*   **Bước 2 - Hậu xử lý và Trích xuất Chẩn đoán:** Vùng ảnh biển báo được bóc tách và lưu giữ tự động trong thư mục chẩn đoán nhằm phục vụ việc kiểm tra chất lượng nhận diện của mô hình. Hệ thống áp dụng quy chuẩn lọc và hiển thị thông minh để xuất ra kết quả có độ tin cậy cao nhất cho người dùng.

### Quy tắc kiểm soát tin cậy tự động:
Để tối ưu hóa tài nguyên tính toán và đảm bảo độ chính xác tuyệt đối, hệ thống tự động áp dụng các quy tắc kiểm tra sau:
1. **Ngưỡng tin cậy tối thiểu (Confidence Threshold):** Áp dụng ngưỡng lọc tin cậy linh hoạt từ 25% (0.25) trở lên để đảm bảo loại bỏ các yếu tố nhiễu môi trường nhưng không bỏ sót biển báo quan trọng.
2. **Loại bỏ trùng lặp (NMS):** Sử dụng thuật toán Non-Maximum Suppression với ngưỡng IoU 45% (0.45) nhằm loại bỏ triệt để các bounding box trùng lặp trên cùng một đối tượng biển báo.
3. **Phân nhóm nhãn tương phản:** Đối với các biển báo có độ tương đồng cao (như biển báo cấm dừng đỗ hay bến xe buýt), hệ thống áp dụng bộ lọc màu sắc của thư viện xử lý ảnh chuyên dụng để đảm bảo màu hiển thị của bounding box tương ứng chuẩn xác với nhóm nhãn hiệu lệnh, cấm hay chỉ dẫn.

---

## 4. Các Tính Năng Độc Đáo Khác Của Hệ Thống

### 4.1. Vẽ Bounding Box & Nhãn Unicode Sắc Nét
Các hệ thống OpenCV truyền thống thường bị bể font hoặc lỗi hiển thị tiếng Việt có dấu (ví dụ: hiển thị dấu hỏi chấm `C??m d??ng...`). Hệ thống đã khắc phục triệt để bằng cách chuyển đổi ảnh sang định dạng PIL và sử dụng các font chữ chuẩn hệ thống (Arial, Tahoma...) giúp nhãn hiển thị Unicode tiếng Việt sắc nét và chuyên nghiệp.

### 4.2. Hệ Thống Log Tự Động Phục Vụ Gỡ Lỗi (Confusion Analysis)
Hệ thống tự động lưu lại lịch sử nhận diện vào tệp CSV `outputs/debug/prediction_log.csv`. Mỗi dòng log ghi nhận chi tiết:
- Tên ảnh và tọa độ BBox.
- Dự đoán chuẩn xác của mô hình YOLOv8l.
- Độ tin cậy của phát hiện.
- Đường dẫn ảnh crop tương ứng giúp kiểm tra lại dễ dàng.

---

## 5. Đánh Giá Thực Nghiệm & Regression Test (Kiểm Thử Sửa Lỗi)
Để minh chứng cho hiệu năng vượt trội của hệ thống mới, chúng tôi đã tiến hành ca kiểm thử đặc biệt **Regression Test** trên hình ảnh thực tế chứa các lỗi nghiêm trọng của mô hình cũ:

- **Biển báo phía trên:** Mô hình YOLOv8l tinh chỉnh mới đã định vị và nhận diện chính xác biển báo cấm xe tải/xe cơ giới thay vì bị nhận diện sai lệch sang nhóm biển cấm dừng đỗ như trước đây, đạt độ tự tin cao.
- **Biển báo phía dưới:** Mô hình YOLOv8l định vị chuẩn xác và phân loại hoàn toàn chính xác biển `"Cấm dừng và đỗ xe"` thay vì bị nhầm lẫn sang biển bến xe buýt như các mô hình chưa tối ưu hóa.

Kết quả thử nghiệm cho thấy tỉ lệ nhận diện đúng biển báo của hệ thống YOLOv8l tinh chỉnh mới tăng lên rõ rệt và cực kỳ ổn định trong môi trường thực tế Việt Nam.

---

## 6. Kết Luận
Đề tài đã hoàn thành xuất sắc các mục tiêu đề ra:
1. Huấn luyện thành công mô hình YOLOv8l với 52 lớp biển báo chuẩn Việt Nam đạt độ chính xác cao.
2. Thiết kế thuật toán hậu xử lý vẽ chữ Unicode tiếng Việt sắc nét, chuyên nghiệp.
3. Thiết kế giao diện Gradio cao cấp, thân thiện, trực quan và dễ sử dụng cho người dùng.
