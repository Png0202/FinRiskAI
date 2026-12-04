# FinRiskAI

FinRiskAI hướng tới cảnh báo sớm rủi ro tài chính theo doanh nghiệp và thời điểm dự báo. Kết quả dự kiến gồm điểm rủi ro, mức cảnh báo, xu hướng và các yếu tố đóng góp vào dự báo.

## Cây thư mục

```text
FinRiskAI/
├── research/                # Câu hỏi nghiên cứu, tổng quan và phương pháp
├── data/
│   ├── raw/                 # Bản gốc từ từng nguồn
│   ├── interim/             # Dữ liệu đang làm sạch hoặc ánh xạ
│   ├── processed/           # Đầu vào đã chuẩn hóa cho thí nghiệm
│   └── metadata/            # Nguồn, phiên bản và từ điển dữ liệu
├── preprocessing/           # Đọc CSV, kiểm tra quan sát và tạo cửa sổ
├── models/
│   ├── baselines/           # BiLSTM → LSTM và vòng huấn luyện PyTorch
│   ├── vmd/                 # Dự kiến: phân rã chuỗi theo cửa sổ
│   ├── fuzzy/               # Dự kiến: hàm thuộc và luật mờ
│   ├── transformer/         # Dự kiến: Transformer cho chuỗi thời gian
│   └── hybrid/              # Dự kiến: kết hợp các nhánh mô hình
├── explainability/          # Dự kiến: SHAP và diễn giải luật mờ
├── evaluation/              # Chia tập thời gian, chọn ngưỡng và tính metrics
├── backend/                 # app.py phục vụ Flask và API demo
├── frontend/                # templates/ (Jinja) và static/ (JS, CSS)
├── database/                # Dự kiến: schema và migration
├── notebooks/               # Khảo sát dữ liệu, thử nghiệm phương pháp
├── reports/                 # weekly/, figures/ và tables/
├── documentation/           # Đặc tả và hướng dẫn kỹ thuật
├── scripts/                 # train_lstm.py và check_environment.py
├── tests/                   # Kiểm thử dashboard và chuỗi huấn luyện
├── configs/                 # Cấu hình thí nghiệm
└── artifacts/               # Checkpoint, tham số và metrics từng lần chạy
```

Các module cũ trong `api/` và `src/finrisk/` chuyển tiếp tới mã ở vị trí mới. Lệnh `python -m api.app` vẫn mở cùng dashboard. Thư mục `.agents/` lưu thông tin cộng tác. Xem [bối cảnh](PROJECT_CONTEXT.md), [nhiệm vụ](TASKS.md) và [quyết định](DECISIONS.md).

## Chạy dashboard demo

Dashboard tái sử dụng khung giao diện, thẻ thống kê và kỹ thuật vẽ biểu đồ canvas của dự án `lstm_web_app`. Bản demo tra cứu doanh nghiệp theo ngày, hiển thị điểm, cảnh báo, xu hướng và các điểm thành phần. Toàn bộ doanh nghiệp và điểm trong bản demo là giả lập.

Dùng Python 3.12 hoặc 3.13. Chạy các lệnh sau bằng PowerShell từ thư mục gốc `FinRiskAI` với lệnh `python` trỏ đến phiên bản Python đã cài.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
& .\.venv\Scripts\python.exe -m backend.app
```

Mở [dashboard cục bộ](http://127.0.0.1:5000/). Flask phục vụ trực tiếp các template, CSS và JavaScript nên dashboard chạy từ mã nguồn.

- `backend/app.py` là điểm chạy Flask. `GET /health` kiểm tra dịch vụ và `GET /api/predict?company=ANP&as_of=2026-09-30` trả báo cáo JSON.
- `frontend/templates/` và `frontend/static/` chứa giao diện Jinja, CSS và biểu đồ.
- `backend/demo_data.py` chứa các kỳ dữ liệu giả lập. `backend/demo_report.py` cộng điểm nền và các yếu tố để tạo điểm minh họa, với mức thấp dưới 40, theo dõi từ 40 đến 64 và cao từ 65.
- Truy vấn lấy kỳ mới nhất vào hoặc trước ngày được chọn. Nếu truy vấn sớm hơn kỳ đầu tiên, dashboard hiển thị thông báo và API trả mã 404.

Dashboard demo có danh sách phụ thuộc riêng tại `backend/requirements.txt`. Xem [hồ sơ môi trường](ENVIRONMENT.md) để thiết lập bộ thư viện học máy và chạy `scripts/check_environment.py`. Xem [kế hoạch dự án](PROJECT_PLAN.md) và [tiến độ](PROGRESS.md) để theo dõi phần huấn luyện và tích hợp dữ liệu thật.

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
  --validation-start 2023-04-01 --test-start 2024-04-01 --observed-through 2025-03-31
```

Mỗi tập cần có cả nhãn 0 và 1. Các mẫu chưa quan sát đủ kỳ hoặc có kỳ nhãn chạm mốc chia tập bị loại. Chuẩn hóa chỉ dùng tập train. Trên tập validation, loss quyết định trọng số được lưu và F1 quyết định ngưỡng phân loại. Tập test được đánh giá một lần với trọng số và ngưỡng đã chọn.

Kết quả được lưu vào `artifacts/lstm-<id>/` với `model.pt`, `config.json`, `history.json` và `metrics.json`. Báo cáo ghi average precision (AP), precision, recall, F1, Brier score và ma trận nhầm lẫn theo thứ tự nhãn 0, 1. Dashboard hiện hiển thị dữ liệu minh họa từ luồng demo web.

## Kiểm thử

Chạy từ thư mục gốc sau khi cài phụ thuộc dashboard. `unittest` tìm các tệp `test*.py` trong `tests/` để kiểm thử web và cách tạo chuỗi, chia tập cho huấn luyện.

```powershell
# Toàn bộ bộ kiểm thử
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
# Một ca kiểm thử
& .\.venv\Scripts\python.exe -m unittest discover -s tests -k test_lookup_uses_only_snapshots -v
```

Mã Python dùng thụt lề 4 dấu cách và tên hàm, biến theo `snake_case`. Các tệp giao diện dùng thụt lề 2 dấu cách và JavaScript đặt tên hàm, biến theo `camelCase`.
