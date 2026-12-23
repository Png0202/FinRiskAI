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

## Quyết định về xử lý mất cân bằng lớp & vận hành cục bộ (22/12/2026)
- **Khung đối sánh E1–E4 (chỉ áp dụng trên tập Train sau chia thời gian):** `E1` (Baseline BCE gốc), `E2` (Random Undersampling tỷ lệ âm:dương `1/3/5/10`, mặc định `5`, chỉ tập Train), `E3` (Weighted `BCEWithLogitsLoss` với `pos_weight = N_negative / N_positive` tính trên tập Train, mặc định tắt), `E4` (Undersampling + Weighted BCE với `pos_weight` tính trên tập Train sau undersampling). Validation và Testing giữ nguyên phân bố gốc; so sánh E1–E4 yêu cầu cùng nguồn/horizon, tập đặc trưng, độ dài cửa sổ và mốc chia thời gian.
- **Kỷ luật báo cáo kết quả thực:** Studio (`/models`, `/models/<key>`, `/datasets/v4finbench`) chỉ hiển thị artifacts thực ở cấp 1 `artifacts/lstm-*` có `source != "synthetic"` (cô lập `artifacts/imbalance_smoke` và các test tổng hợp trong thư mục tạm). Cột `ROC-AUC` chỉ đọc trực tiếp từ `metrics.json` khi có, để trống (`—`) khi thiếu, không suy diễn.
- **Tách runtime `.venv` và `.venv-train`:** Web Studio chạy bằng `.venv` (có `flask`, `duckdb`; `torch` lỗi `WinError 126`). Worker huấn luyện cục bộ luôn ưu tiên `.venv-train` (đã xác minh `torch==2.8.0+cpu`, `scikit-learn==1.9.1`, `pandas==3.1.2`, `pyarrow==27.0.0` sau khi người dùng phê duyệt cài binary-only từ PyPI) và vẫn giữ kiểm tra preflight `pandas`/`pyarrow` trước khi chạy V4FinBench Parquet cục bộ; không tự cài phụ thuộc khi chưa có phê duyệt của người dùng.
