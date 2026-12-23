# FinRiskAI

FinRiskAI phát triển **FinRisk AI Web Application** cho bài toán **Financial Distress Early Warning** (dự báo kiệt quệ tài chính trước **1 năm**) trên bộ dữ liệu chuẩn **V4FinBench**, hướng tới kiến trúc **VMD + Fuzzy + Transformer + XAI** và đánh giá theo bộ chỉ số chính **PR-AUC, Recall, F1-Score**.

## Cây thư mục

```text
FinRiskAI/
├── research/                # Câu hỏi nghiên cứu, tổng quan và phương pháp
├── data/
│   ├── raw/                 # Bản gốc từ từng nguồn (hoặc gắn trực tiếp trên Kaggle)
│   ├── interim/             # Dữ liệu đang làm sạch hoặc CSV tải lên Studio
│   ├── processed/           # Đầu vào đã chuẩn hóa cho thí nghiệm
│   └── metadata/            # Từ điển dữ liệu V4FinBench (column_descriptions.md)
├── preprocessing/           # v4finbench.py (Parquet) và sequences.py (CSV, cửa sổ)
├── models/
│   ├── baselines/           # BiLSTM → LSTM và vòng huấn luyện PyTorch
│   ├── vmd/                 # Dự kiến: phân rã chuỗi theo cửa sổ
│   ├── fuzzy/               # Dự kiến: hàm thuộc và luật mờ
│   ├── transformer/         # Dự kiến: Transformer cho chuỗi thời gian
│   └── hybrid/              # Dự kiến: kết hợp các nhánh mô hình
├── explainability/          # Dự kiến: SHAP và diễn giải luật mờ
├── evaluation/              # Chia tập thời gian, chọn ngưỡng và tính metrics
├── backend/                 # app.py, studio.py, cloud.py và training_worker.py
├── frontend/                # templates/ (Jinja, gồm studio/) và static/ (JS, CSS)
├── database/                # Dự kiến: schema và migration
├── notebooks/               # Khảo sát dữ liệu, thử nghiệm phương pháp
├── reports/                 # weekly/, figures/ và tables/
├── documentation/           # Đặc tả và hướng dẫn kỹ thuật
├── scripts/                 # train_lstm.py và check_environment.py
├── tests/                   # Kiểm thử ứng dụng Studio, Kaggle và chuỗi huấn luyện
├── configs/                 # Cấu hình thí nghiệm
└── artifacts/               # Checkpoint, tham số và metrics từng lần chạy
```

Các module cũ trong `api/` và `src/finrisk/` chuyển tiếp tới mã ở vị trí mới. Lệnh `python -m api.app` vẫn mở cùng dashboard. Thư mục `.agents/` lưu thông tin cộng tác. Xem [bối cảnh](PROJECT_CONTEXT.md), [nhiệm vụ](TASKS.md) và [quyết định](DECISIONS.md).

## Chạy giao diện Studio và Kết nối Kaggle

Giao diện cục bộ chỉ giữ ba khu vực làm việc thực tế: **Bộ dữ liệu** (`/datasets`), **Kết nối Kaggle** (`/kaggle`) và **Kho mô hình** (`/models`). Các thông báo trạng thái và lỗi hiển thị dưới dạng thông báo nổi (toast) tự động ẩn sau vài giây.

Dùng Python 3.12 hoặc 3.13. Chạy các lệnh sau bằng PowerShell từ thư mục gốc `FinRiskAI` với lệnh `python` trỏ đến phiên bản Python đã cài.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
& .\.venv\Scripts\python.exe -m backend.app
```

Mở [ứng dụng cục bộ](http://127.0.0.1:5000/) (tự động chuyển tới `/datasets`).

- `backend/app.py` khởi chạy Flask và `GET /health` kiểm tra trạng thái dịch vụ.
- `backend/studio.py`, `backend/cloud.py` và `backend/training_worker.py` quản lý bộ dữ liệu CSV tải lên (`data/interim/studio/`), xác thực Kaggle CLI, đóng gói kernel riêng tư và đồng bộ mô hình thật (tự động loại bỏ các checkpoint nguồn `synthetic`).
- `frontend/templates/` và `frontend/static/toast.js` phục vụ giao diện Jinja, CSS và thông báo nổi.

Xem [hồ sơ môi trường](ENVIRONMENT.md) để thiết lập bộ thư viện học máy và chạy `scripts/check_environment.py`. Xem [kế hoạch dự án](PROJECT_PLAN.md) và [tiến độ](PROGRESS.md) để theo dõi lộ trình nghiên cứu.

## Huấn luyện LSTM

FinRiskAI chuyển kiến trúc BiLSTM → LSTM, dropout, dừng sớm theo validation loss và lưu lịch sử từ `lstm_web_app` sang PyTorch. Mỗi dự báo dùng một chuỗi chỉ tiêu số của cùng doanh nghiệp đến ngày quan sát. LSTM dùng để so sánh với các mô hình trong kế hoạch dự án.

Dùng Python 3.12 hoặc 3.13 x64. Chạy từ thư mục gốc trong PowerShell. Nếu lệnh `python` trỏ đến phiên bản khác, dùng đường dẫn tới Python phù hợp khi tạo `.venv-train`.

```powershell
python -m venv .venv-train
& .\.venv-train\Scripts\python.exe -m pip install -r requirements-training.txt
& .\.venv-train\Scripts\python.exe -m scripts.train_lstm --demo
```

Lệnh demo tạo chuỗi tháng giả lập và huấn luyện trên CPU. Các kết quả minh họa chỉ dùng để kiểm tra luồng huấn luyện.

Với dữ liệu của bạn, chuẩn bị CSV UTF-8 có một dòng cho mỗi doanh nghiệp và ngày. Dùng ngày mà toàn bộ chỉ tiêu trong dòng đã có thể được biết.

| Cột | Nội dung |
| --- | --- |
| `company_id` | Mã doanh nghiệp |
| `as_of_date` | Ngày có dữ liệu, định dạng `YYYY-MM-DD` |
| `label` | `1` nếu có sự kiện trong kỳ quan sát, `0` nếu đã quan sát đủ kỳ mà không có sự kiện |
| `label_end_date` | Ngày cuối kỳ quan sát nhãn, sau `as_of_date` |
| Các cột đặc trưng | Số hữu hạn, có cùng định nghĩa và đơn vị giữa các kỳ |

Có thể để trống cả hai cột nhãn cho những dòng chỉ dùng làm lịch sử. Chuỗi mặc định dùng sáu kỳ gần nhất, gồm kỳ đang dự báo. Nên dùng dữ liệu có tần suất đều. Ví dụ lệnh dưới đây dùng các mốc chia tập minh họa.

```powershell
& .\.venv-train\Scripts\python.exe -m scripts.train_lstm --csv data/processed/financial.csv `
  --features debt_to_assets current_ratio operating_margin `
  --split-ratios 70 15 15
```

Cũng có thể truyền trực tiếp các mốc ngày tường minh qua `--validation-start`, `--test-start` và `--observed-through`. Mỗi tập cần có cả nhãn 0 và 1. Các mẫu chưa quan sát đủ kỳ hoặc có kỳ nhãn chạm mốc chia tập bị loại. Chuẩn hóa chỉ dùng tập train. Trên tập validation, loss quyết định trọng số được lưu và F1 quyết định ngưỡng phân loại. Tập test được đánh giá một lần với trọng số và ngưỡng đã chọn.

Kết quả được lưu vào `artifacts/lstm-<id>/` với `model.pt`, `config.json`, `history.json` và `metrics.json`. Báo cáo ghi average precision (AP), precision, recall, F1, Brier score và ma trận nhầm lẫn theo thứ tự nhãn 0, 1.

## Huấn luyện trên Kaggle Cloud

Màn hình `/kaggle` hiển thị trạng thái cài đặt Kaggle CLI, tên tài khoản đã kết nối và phương thức xác thực. Cài thêm gói Kaggle CLI vào `.venv-train` và đăng nhập một lần trước khi dùng:

```powershell
& .\.venv-train\Scripts\python.exe -m pip install -r requirements-kaggle.txt
& .\.venv-train\Scripts\kaggle.exe auth login
```

Tại `/datasets/v4finbench`, bộ dữ liệu công khai `sebastiantomczak10/v4-group-corporate-bankruptcy` (~5,18 GB) được gắn trực tiếp qua `dataset_sources` vào kernel riêng tư trên Kaggle mà không cần tải về máy cục bộ (mặc định dùng `h2 · company_years_h2.parquet` cho khoảng dự báo 1 năm trong tương lai). Với bộ dữ liệu CSV tải lên tại `/datasets/<id>`, hệ thống đóng gói kèm CSV vào kernel riêng tư (`<username>/finrisk-<job_id>`). Trang tác vụ `/jobs/<id>` hiển thị thanh tiến trình động, danh sách bước thực hiện, cửa sổ nhật ký thời gian thực và tự động đồng bộ `model.pt`, `config.json`, `history.json`, `metrics.json` rồi chuyển thẳng sang trang **Chi tiết mô hình** (`/models/<id>`) ngay khi huấn luyện xong.

## Kiểm thử

Chạy từ thư mục gốc sau khi cài phụ thuộc web. `unittest` tìm các tệp `test*.py` trong `tests/` để kiểm thử định tuyến, luồng Kaggle/Studio và tạo chuỗi huấn luyện.

```powershell
# Toàn bộ bộ kiểm thử
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
# Một ca kiểm thử
& .\.venv\Scripts\python.exe -m unittest discover -s tests -k test_kaggle_account_display -v
```

Mã Python dùng thụt lề 4 dấu cách và tên hàm, biến theo `snake_case`. Các tệp giao diện dùng thụt lề 2 dấu cách và JavaScript đặt tên hàm, biến theo `camelCase`.

Trang **Bộ dữ liệu → V4FinBench** hiển thị tổng quan benchmark, thiết kế đối sánh, công cụ tính chỉ số từ ma trận nhầm lẫn và mục chia tập dữ liệu theo tỷ lệ phần trăm thời gian (**Training Set / Validation Set / Testing Set**) kèm thống kê xem trước mẫu và nhãn. Xem số liệu h2 trong [báo cáo kiểm toán](data_audit.md). Để chạy kiểm thử JavaScript bằng Node.js từ gốc dự án, dùng `node --test tests/test_confusion_metrics.cjs tests/test_dataset_splits.cjs`.
