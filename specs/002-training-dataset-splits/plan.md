# Implementation Plan: Chia tập dữ liệu Training, Validation và Testing khi khởi chạy huấn luyện

**Branch**: `[002-training-dataset-splits]` | **Date**: 2026-12-05 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/002-training-dataset-splits/spec.md`

## Summary

Bổ sung cấu hình chia tập dữ liệu trực tiếp theo tỷ lệ phần trăm (`%`) cho **Training Set**, **Validation Set** và **Testing Set** ngay trong mục **Khởi chạy huấn luyện** của Studio (`/datasets/<key>`), tự động quy đổi sang các mốc cắt theo thứ tự thời gian chống rò rỉ kỳ nhãn, đồng thời hiển thị trực tiếp phạm vi thời gian, số mẫu cửa sổ, phân bố nhãn dương/âm và số mẫu bị loại ở vùng biên khi dữ liệu có sẵn trên máy. Hỗ trợ đồng bộ trên cả huấn luyện CPU cục bộ lẫn Kaggle Cloud (`scripts/train_lstm.py --split-ratios`) mà vẫn bảo toàn hợp đồng mốc ngày hiện hữu.

## Technical Context

**Language/Version**: Python 3.12 / 3.13, Vanilla JavaScript (ES2020)

**Primary Dependencies**: Flask, Jinja2, DuckDB (đọc siêu dữ liệu Parquet cục bộ), PyTorch (vòng huấn luyện `RiskLSTM`)

**Storage**: Tệp Parquet (`data/raw/v4finbench/`), CSV làm sạch (`data/interim/studio/<id>/selected.csv`), JSON cấu hình mô hình (`artifacts/lstm-<id>/config.json`)

**Testing**: Python `unittest` (`tests/`) và Node.js `node --test` (`tests/*.cjs`)

**Target Platform**: Windows / Linux web server cục bộ & môi trường thực thi Kaggle Kernel

**Project Type**: Web application + ML training pipeline

**Performance Goals**: Cập nhật thống kê xem trước 3 tập trên trình duyệt `< 10 ms` sau mỗi thao tác đổi tỷ lệ hoặc cửa sổ; trích xuất bucket Parquet 820 MB có lưu đệm `< 2 s` lần đầu và `< 1 ms` các lần kế tiếp.

**Constraints**: Cấm chia ngẫu nhiên trộn lẫn thời gian; cấm dùng nhãn `0/1` để dịch chuyển ranh giới chia tập; không ghi đè thay đổi chưa commit của cộng tác viên; giữ tương thích ngược với tham số `--validation-start / --test-start / --observed-through`.

**Scale/Scope**: Hỗ trợ bộ dữ liệu tới ~1,1 triệu quan sát doanh nghiệp–năm (`V4FinBench`) và mọi bộ CSV doanh nghiệp tải lên (`window` từ 1 đến 60 kỳ).

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **Pre-Research Check**:
  - *II. Data Integrity*: ĐẠT — Không sửa đổi tệp Parquet/CSV gốc; đếm chính xác trên dữ liệu đã xác thực khóa `(company_id, as_of_date)`.
  - *III. Prevention of Data Leakage*: ĐẠT — Tỷ lệ `%` chỉ dùng để chọn cặp ngày cắt theo thứ tự thời gian; mọi mẫu có `label_end_date` chạm/vượt mốc tập kế tiếp vẫn bị loại nghiêm ngặt qua `split_windows`; không nhìn nhãn khi chọn mốc cắt.
  - *IV. Scientific Reproducibility*: ĐẠT — Lưu cả `split_ratios` và ba mốc ngày thực tế (`validation_start`, `test_start`, `observed_through`) vào `config.json`.
  - *VII. Modular Architecture*: ĐẠT — Đặt thuật toán chia tỷ lệ thời gian tại `evaluation/temporal.py`, trích xuất bucket tại `backend/dataset_profile.py`, giao diện tại `frontend/templates/studio/dataset.html` & `frontend/static/dataset-splits.js`, giữ nguyên hợp đồng tương thích ngược.
  - *VIII. Testing and Validation*: ĐẠT — Thực hiện theo TDD với kiểm thử đơn vị Python, kiểm thử luồng Studio/Kaggle và kiểm thử Node.js cho logic trình duyệt.
  - *X. Documentation Synchronization*: ĐẠT — Cập nhật `README.md` và `PROGRESS.md` đồng bộ cùng mã nguồn.
- **Post-Design Check**: ĐẠT toàn bộ các cổng kiểm soát trên; không phát sinh ngoại lệ hay vi phạm Constitution.

## Project Structure

### Documentation (this feature)

```text
specs/002-training-dataset-splits/
├── plan.md              # Kế hoạch triển khai kỹ thuật
├── research.md          # Nghiên cứu phương án quy đổi tỷ lệ thời gian & hiệu năng
├── data-model.md        # Mô hình dữ liệu và ràng buộc trường
├── quickstart.md        # Hướng dẫn chạy kiểm thử và xác minh giao diện
├── contracts/
│   └── training-splits.md
└── tasks.md             # Danh sách công việc theo từng User Story
```

### Source Code (repository root)

```text
evaluation/
└── temporal.py                      # Bổ sung SplitBucket, validate_split_ratios, resolve_temporal_split_by_ratios

backend/
├── dataset_profile.py               # Bổ sung parquet_split_buckets và csv_split_buckets (có lru_cache)
└── studio.py                        # Truyền split_profiles ra trang dataset và xử lý train-pct/val-pct/test-pct tại POST /train/<key>

scripts/
└── train_lstm.py                    # Hỗ trợ --split-ratios TRAIN VAL TEST và ghi split_ratios vào config.json

frontend/
├── templates/studio/dataset.html    # Khối Chia tập dữ liệu (Training / Validation / Testing) trong Khởi chạy huấn luyện
└── static/
    ├── dataset-splits.js            # Tính toán trực tiếp khoảng ngày, mẫu, nhãn dương/âm và cảnh báo trên trình duyệt
    └── style.css                    # Định kiểu thanh tỷ lệ và 3 thẻ Training / Validation / Testing

tests/
├── test_temporal_splits.py          # Kiểm thử đơn vị thuật toán quy đổi tỷ lệ thời gian và CLI train_lstm
├── test_studio_kaggle.py            # Kiểm thử giao diện, xác thực tỷ lệ và đóng gói tham số Kaggle/cục bộ
└── test_dataset_splits.cjs          # Kiểm thử Node.js cho dataset-splits.js
```

**Structure Decision**: Giữ nguyên kiến trúc phân tầng hiện hữu của FinRiskAI (`evaluation/`, `backend/`, `scripts/`, `frontend/`, `tests/`), đảm bảo `evaluation/temporal.py` và `scripts/train_lstm.py` nằm sẵn trong danh sách `SOURCES` của `backend/cloud.py` để chạy đồng nhất trên Kaggle Cloud.
