# Bối cảnh FinRiskAI

FinRiskAI phát triển **FinRisk AI Web Application** cho bài toán **Financial Distress Early Warning** (cảnh báo sớm kiệt quệ tài chính doanh nghiệp) với khoảng dự báo chính **1 năm trong tương lai**.

- **Bộ dữ liệu chốt Tuần 1:** **V4FinBench** (`sebastiantomczak10/v4-group-corporate-bankruptcy` trên Kaggle · 1.106.879 quan sát doanh nghiệp-năm của 203.900 doanh nghiệp giai đoạn 2006–2021, từ điển cột lưu tại `data/metadata/column_descriptions.md`), kết hợp khả năng nạp CSV doanh nghiệp Việt Nam để kiểm tra ứng dụng.
- **Mô hình đề xuất:** **VMD + Fuzzy + Transformer + XAI** (đối sánh với baseline LSTM PyTorch đã triển khai).
- **Chỉ số đánh giá chính:** **PR-AUC, Recall, F1-Score**.

Tra [README](README.md) để chạy ứng dụng và huấn luyện Kaggle Cloud, [quyết định](DECISIONS.md) để xem các định hướng đã chốt, [kế hoạch](PROJECT_PLAN.md) để xem lộ trình 15 tuần và [tiến độ](PROGRESS.md) để theo dõi kết quả hoàn thành.
