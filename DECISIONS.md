# Quyết định kỹ thuật và nghiên cứu

## Định hướng chốt Tuần 1
- **Tập dữ liệu chuẩn:** **V4FinBench** (`sebastiantomczak10/v4-group-corporate-bankruptcy`), gắn trực tiếp qua `dataset_sources` khi huấn luyện trên Kaggle Cloud; dùng tệp **`company_years_h2.parquet`** cho khoảng dự báo 1 năm trong tương lai ($h=1$, trong khi `h1` tương ứng $h=0$ năm hiện tại).
- **Bài toán & nhãn sự kiện:** **Financial Distress Early Warning** với nhãn nhị phân `main_label` (tiêu chí tổ hợp mất khả năng thanh toán, sinh lời âm và thanh khoản thấp: $\text{Equity}/\text{Total Assets} < 0$, $\text{EBITDA}/\text{Total Assets} < 0$, $\text{Current Assets}/\text{Short-term Liabilities} \le 0.6$).
- **Khoảng dự báo chính:** **1 năm trong tương lai** ($h=1$).
- **Kiến trúc mô hình đề xuất:** **VMD + Fuzzy + Transformer + XAI**, đặt đối sánh trên cùng mốc chia thời gian với baseline `RiskLSTM` hiện có.
- **Chỉ số đánh giá chính:** **PR-AUC** (Average Precision), **Recall** và **F1-Score** (chọn ngưỡng phân loại tối ưu F1 trên tập validation, khóa đánh giá một lần trên tập test).
- **Sản phẩm cuối cùng:** **FinRisk AI Web Application**.

## Quyết định về cấu trúc mã nguồn
- Dùng bố cục theo mục 9 của kế hoạch dự án. Đặt mã triển khai ở các thư mục chức năng cấp gốc và giữ các tên import cũ làm điểm chuyển tiếp.
- Đặt LSTM trong `models/baselines/`. Các nhánh `models/vmd/`, `models/fuzzy/`, `models/transformer/`, `models/hybrid/` và `explainability/` (XAI) có vị trí riêng cho lộ trình tuần 5–11.
- Giữ Flask/Jinja cho giao diện Studio & quản lý huấn luyện Kaggle Cloud hiện có (`/datasets`, `/kaggle`, `/models`), loại bỏ các trang mô phỏng dữ liệu giả lập.
