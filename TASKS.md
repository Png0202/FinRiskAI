# Nhiệm vụ FinRiskAI

- **TASK-001 · Hoàn thành.** Codex và Antigravity đã review kiến trúc và thống nhất chống rò rỉ nhãn theo thời gian.
- **TASK-002 · Hoàn thành (Chốt Tuần 1 & tích hợp Kaggle Cloud).** Đã chốt bộ dữ liệu **V4FinBench**, bài toán **Financial Distress Early Warning** (dự báo trước **1 năm** · `company_years_h2.parquet`), bộ chỉ số chính **PR-AUC / Recall / F1-Score**, hướng mô hình **VMD + Fuzzy + Transformer + XAI**, tải từ điển dữ liệu `data/metadata/column_descriptions.md` và hoàn thiện luồng gắn trực tiếp `V4FinBench` trên Kaggle Cloud.
- **Việc tiếp theo theo kế hoạch (Tuần 2–4).** Chạy thực nghiệm baseline trên `V4FinBench (h2)` qua Kaggle Cloud, thống kê phân phối nhãn/khuyết thiếu theo năm và chuẩn bị pipeline tiền xử lý cho các nhánh `VMD`, `Fuzzy`, `Transformer`, `XAI`.

Xem [tiến độ](PROGRESS.md) để tra lịch sử thay đổi và kết quả kiểm thử.
