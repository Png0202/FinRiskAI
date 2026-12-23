# Tổng quan nghiên cứu V4FinBench

Người đọc cần tra quy mô benchmark và tập h2 đã kiểm toán, xem thiết kế nghiên cứu đề xuất và xem hiệu quả dự báo theo từng lần chạy và tập đánh giá ngay trên trang bộ dữ liệu.

## Tiêu chí nghiệm thu

- Hiển thị phạm vi, nguồn và giấy phép riêng cho số liệu benchmark và h2.
- Nêu 8 baseline, 5 hybrid và 1 mô hình đề xuất, phương pháp đánh giá và giới hạn chuỗi.
- Chọn lần chạy V4FinBench và tập test hoặc validation. Đọc số đếm từ ma trận nhầm lẫn đã lưu, tính sáu chỉ số, hiển thị AP và Brier khi có. Bỏ qua ma trận sai và nguồn mô phỏng. Hiển thị trạng thái trống khi thiếu bằng chứng.
- Đọc thống kê tổng quan từ Parquet thực có trên máy. CSV tải lên được lưu nguyên gốc, làm sạch theo dòng, kiểm tra trùng khóa và chuẩn hóa dùng thống kê train. Bỏ trần cố định 2 MiB cho upload.
