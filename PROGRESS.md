# Tiến độ FinRisk AI

## Tuần 1 · Khảo sát và thiết lập môi trường

Đã lập [kế hoạch 15 tuần](PROJECT_PLAN.md), khảo sát máy, lập [hồ sơ môi trường](ENVIRONMENT.md) và tích hợp dashboard demo dùng dữ liệu giả lập. Đã chuyển luồng train LSTM sang PyTorch để thử với chuỗi chỉ tiêu tài chính giả lập.

| Hạng mục | Phụ trách dự kiến | Trạng thái |
| --- | --- | --- |
| Khảo sát CPU, RAM, GPU, driver, CUDA, ổ đĩa, Windows | A và B | Hoàn tất khảo sát. Kiểm tra CUDA trong PyTorch chờ cài thư viện. |
| Kiểm tra Python và Git, chọn nguồn chính thức | B | Đã được xác nhận cài đặt. Tải từ Python.org và GitHub bị chặn ở cổng 443 với lỗi curl (7) Bad access. |
| Tạo `.gitignore` cho Python, React và AI/ML | B | Đã tạo. Kiểm tra bằng Git chờ công cụ. |
| Tạo môi trường Python, cài PyTorch CPU và các thư viện | B | Dashboard dùng `.venv`. Huấn luyện dùng `.venv-train` với Python 3.12 và bộ phụ thuộc riêng. |
| Kiểm tra import, CPU/CUDA, phép tính Tensor và tạo `requirements.txt` | B | Đã kiểm tra nạp PyTorch CPU 2.8.0 và tính tensor. Dùng `requirements-training.txt` để cài các gói huấn luyện. |
| Khởi tạo và kiểm tra repo Git | B | Chưa thực hiện, phụ thuộc Git hoạt động và quyền ghi `.git`. |
| Chốt nguồn dữ liệu, nhãn sự kiện và thời hạn dự báo | A | Hoàn tất chốt Tuần 1: tập **V4FinBench**, bài toán **Financial Distress Early Warning**, dự báo **1 năm tới** (`company_years_h2.parquet`), chỉ số chính **PR-AUC, Recall, F1-Score**, mô hình đề xuất **VMD + Fuzzy + Transformer + XAI**. |
| Chốt đầu vào và đầu ra cho API cảnh báo | B | Chưa bắt đầu. |
| Tích hợp dashboard demo và API tra cứu | B | Đã có bản tra cứu doanh nghiệp, ngày, xu hướng và các yếu tố tính điểm trên dữ liệu giả lập. |
| Chuyển luồng huấn luyện LSTM | A và B | Đã chạy 20 epoch trên dữ liệu giả lập, kiểm tra đường đọc CSV và nạp lại trọng số. Hướng dẫn nằm trong [README](README.md#huấn-luyện-lstm). |

Sau mỗi tuần, cập nhật kết quả kiểm chứng, vướng mắc, người phụ trách và việc tiếp theo.

## Tái cấu trúc repository · 04/12/2026

Đã tổ chức thư mục theo mục 9 của kế hoạch Word, tách dashboard thành `backend/` và `frontend/`, mã tạo chuỗi sang `preprocessing/`, LSTM sang `models/baselines/` và đánh giá sang `evaluation/`. [README](README.md#cây-thư-mục) ghi vị trí các nhánh nghiên cứu, dữ liệu, tài liệu và báo cáo.

Trên bản sao chỉ gồm các tệp nguồn và tài liệu thuộc phạm vi Git, dùng hai môi trường Python hiện có: 7/7 test đạt, cả đường import mới và cũ tải được cùng ứng dụng/mô hình. Luồng demo LSTM chạy 1 epoch trên CPU và tạo đủ checkpoint, cấu hình, lịch sử và metrics trong thư mục thử tạm. Dashboard đang chạy trả HTTP 200 cho trang chính, CSS, health và một truy vấn dự báo.

## Hoàn thiện Studio, Kaggle Cloud và tích hợp V4FinBench · 05/12/2026

Đã tích hợp blueprint `studio` (`backend/studio.py`, `backend/cloud.py`, `backend/training_worker.py`) vào `backend/app.py`, lược bỏ các trang mô phỏng dữ liệu giả lập và trang trống, chỉ giữ 3 khu vực chính: `/datasets`, `/kaggle`, `/models`. Cập nhật trang `/kaggle` hiển thị tên tài khoản đang kết nối cùng phương thức xác thực từ Kaggle CLI và chuyển thông báo sang dạng thông báo nổi (`frontend/static/toast.js`) tự ẩn sau 4 giây.

Cập nhật định hướng chốt Tuần 1: tải từ điển 131 biến `data/metadata/column_descriptions.md`, xây dựng `preprocessing/v4finbench.py` nạp Parquet `V4FinBench` (mặc định `h2` = dự báo 1 năm tới), chuẩn hóa/winsorize chống rò rỉ trên tập train và gắn trực tiếp `sebastiantomczak10/v4-group-corporate-bankruptcy` qua `dataset_sources` khi đẩy kernel lên Kaggle Cloud. Bổ sung thanh tiến trình, danh sách bước thực thi, cửa sổ trạng thái trực tiếp và cơ chế tự động đồng bộ chuyển thẳng sang trang Chi tiết mô hình tại `/jobs/<id>`.
