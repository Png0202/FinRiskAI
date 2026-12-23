---
description: "Task list for Chia tập dữ liệu Training, Validation và Testing khi khởi chạy huấn luyện"
---

# Tasks: Chia tập dữ liệu Training, Validation và Testing khi khởi chạy huấn luyện

**Input**: Design documents from `/specs/002-training-dataset-splits/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/training-splits.md](contracts/training-splits.md)

**Tests**: Áp dụng TDD (`superpowers:test-driven-development`) theo quy định tại `AGENTS.md` và Constitution Mục VIII — viết kiểm thử trước và xác nhận FAIL đúng lý do trước khi viết mã sản xuất.

**Organization**: Các task được nhóm theo từng User Story (P1 → P2 → P3) để kiểm thử độc lập từng lát cắt giá trị.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Có thể chạy song song (khác tệp, không phụ thuộc task chưa xong)
- **[Story]**: Nhãn User Story (`[US1]`, `[US2]`, `[US3]`)
- Bao gồm đường dẫn tệp chính xác và trích dẫn `data-model.md` cho các trường ràng buộc.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Kiểm tra cấu hình bỏ qua tệp tạm của dự án và xác nhận bộ kiểm thử nền đang xanh trước khi thay đổi.

- [X] T001 Kiểm tra `.gitignore` và chạy bộ kiểm thử cơ sở hiện hành trong `tests/test_studio_kaggle.py` cùng `tests/test_confusion_metrics.cjs`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Xây dựng thuật toán lõi quy đổi tỷ lệ phần trăm sang mốc thời gian chống rò rỉ nhãn theo TDD, dùng chung cho toàn bộ các User Story.

**⚠️ CRITICAL**: Hoàn tất Phase 2 trước khi triển khai giao diện và tích hợp biểu mẫu.

- [X] T002 Viết bộ kiểm thử đơn vị (RED) cho xác thực tỷ lệ và quy đổi mốc cắt thời gian tại `tests/test_temporal_splits.py`
- [X] T003 Triển khai (GREEN) xác thực `SplitRatioInput.train_pct`, `SplitRatioInput.val_pct`, `SplitRatioInput.test_pct` và quy đổi `SplitBucket.as_of_date`, `SplitBucket.label_end_date`, `SplitBucket.seq_len`, `SplitBucket.total`, `SplitBucket.positive`, `SplitBucket.negative` sang `ResolvedSplitSummary.validation_start`, `ResolvedSplitSummary.test_start`, `ResolvedSplitSummary.observed_through`, `ResolvedSplitSummary.total_windows`, `ResolvedSplitSummary.retained_windows`, `ResolvedSplitSummary.excluded_windows`, `ResolvedSplitSummary.splits` cùng `SplitPartitionStats.start_date`, `SplitPartitionStats.end_date`, `SplitPartitionStats.samples`, `SplitPartitionStats.actual_pct`, `SplitPartitionStats.positive`, `SplitPartitionStats.negative` (tham chiếu `data-model.md`) trong `evaluation/temporal.py`

**Checkpoint**: Thuật toán chia tập theo tỷ lệ thời gian sẵn sàng và đạt 100% kiểm thử đơn vị.

---

## Phase 3: User Story 1 - Xem rõ cấu trúc ba tập Training Set, Validation Set và Testing Set trước khi huấn luyện (Priority: P1) 🎯 MVP

**Goal**: Hiển thị tường minh khối **Chia tập dữ liệu** với 3 tập **Training Set**, **Validation Set** và **Testing Set** (tỷ lệ `%`, vai trò và phạm vi thời gian) trong mục **Khởi chạy huấn luyện** của `/datasets/<key>`.

**Independent Test**: Mở `GET /datasets/v4finbench` và `GET /datasets/<csv_id>`, xác nhận xuất hiện đầy đủ 3 ô tỷ lệ `train-pct`, `val-pct`, `test-pct` cùng 3 thẻ **Training Set**, **Validation Set**, **Testing Set** hiển thị vai trò và giai đoạn thời gian.

### Tests for User Story 1 ⚠️

- [X] T004 [P] [US1] Viết kiểm thử hiển thị khối **Training Set / Validation Set / Testing Set** trên trang chi tiết bộ dữ liệu (RED) trong `tests/test_studio_kaggle.py`

### Implementation for User Story 1

- [X] T005 [P] [US1] Bổ sung kiểu dáng cho thanh tỷ lệ và lưới 3 thẻ phân tập trong `frontend/static/style.css`
- [X] T006 [US1] Cập nhật mục **Khởi chạy huấn luyện** hiển thị 3 ô nhập `train-pct`, `val-pct`, `test-pct` (ràng buộc theo `data-model.md`: `SplitRatioInput.train_pct`, `SplitRatioInput.val_pct`, `SplitRatioInput.test_pct`) và 3 thẻ **Training Set**, **Validation Set**, **Testing Set** trong `frontend/templates/studio/dataset.html`

**Checkpoint**: User Story 1 hiển thị đầy đủ trên giao diện và vượt qua kiểm thử kết xuất trang.

---

## Phase 4: User Story 2 - Thiết lập và điều chỉnh ranh giới chia ba tập dữ liệu an toàn theo thời gian (Priority: P2)

**Goal**: Cho phép gửi tỷ lệ `%` của 3 tập khi bấm **Bắt đầu huấn luyện** (cả CPU cục bộ và Kaggle Cloud), kiểm tra hợp lệ chống rò rỉ nhãn / thiếu lớp nhãn, truyền `--split-ratios` vào `scripts/train_lstm.py` và lưu cấu hình vào `config.json`.

**Independent Test**: Gửi `POST /train/<key>` với tỷ lệ hợp lệ và tỷ lệ sai / thiếu lớp nhãn; kiểm tra CLI `scripts/train_lstm.py --split-ratios` tạo đúng `config.json`.

### Tests for User Story 2 ⚠️

- [X] T007 [P] [US2] Viết kiểm thử CLI `--split-ratios` và ghi nhận `split_ratios` vào `config.json` (RED) trong `tests/test_temporal_splits.py`
- [X] T008 [US2] Viết kiểm thử `POST /train/<key>` với `train-pct / val-pct / test-pct` (hợp lệ, tổng khác 100%, thiếu nhãn dương/âm và đóng gói kernel Kaggle) (RED) trong `tests/test_studio_kaggle.py`

### Implementation for User Story 2

- [X] T009 [P] [US2] Bổ sung tham số `--split-ratios` và lưu metadata `split_ratios` kèm `ResolvedSplitSummary.validation_start`, `ResolvedSplitSummary.test_start`, `ResolvedSplitSummary.observed_through` (tham chiếu `data-model.md`) trong `scripts/train_lstm.py`
- [X] T010 [US2] Xử lý `train-pct`, `val-pct`, `test-pct` (kèm tương thích ngược mốc ngày) và kiểm tra đủ nhãn `{0, 1}` tại `POST /train/<key>` trong `backend/studio.py`

**Checkpoint**: User Story 1 và User Story 2 hoạt động đầu–cuối cho cả huấn luyện cục bộ lẫn Kaggle Cloud.

---

## Phase 5: User Story 3 - Xem trước quy mô phân bổ dữ liệu của từng tập trước khi chạy huấn luyện (Priority: P3)

**Goal**: Cung cấp thống kê xem trước tức thì (khoảng ngày, số mẫu cửa sổ, tỷ trọng `%` thực tế, nhãn dương/âm, số mẫu bị loại ở vùng biên kỳ nhãn và cảnh báo lỗi) ngay khi người dùng thay đổi tỷ lệ `%`, độ dài cửa sổ hoặc kỳ dự báo.

**Independent Test**: Chạy kiểm thử Node cho `frontend/static/dataset-splits.js` và kiểm tra payload `split_profiles` nhúng trong trang `/datasets/v4finbench` và `/datasets/<csv_id>`.

### Tests for User Story 3 ⚠️

- [X] T011 [P] [US3] Viết kiểm thử trích xuất bucket Parquet/CSV có lưu đệm (RED) trong `tests/test_temporal_splits.py`
- [X] T012 [P] [US3] Viết kiểm thử Node.js cho bộ tính toán xem trước phân tập và cảnh báo trên trình duyệt (RED) tại `tests/test_dataset_splits.cjs`

### Implementation for User Story 3

- [X] T013 [P] [US3] Triển khai `parquet_split_buckets` và `csv_split_buckets` tạo `SplitBucket.as_of_date`, `SplitBucket.label_end_date`, `SplitBucket.seq_len`, `SplitBucket.total`, `SplitBucket.positive`, `SplitBucket.negative` (tham chiếu `data-model.md`) trong `backend/dataset_profile.py`
- [X] T014 [P] [US3] Triển khai logic tính toán xem trước `SplitPartitionStats.start_date`, `SplitPartitionStats.end_date`, `SplitPartitionStats.samples`, `SplitPartitionStats.actual_pct`, `SplitPartitionStats.positive`, `SplitPartitionStats.negative` và `ResolvedSplitSummary.excluded_windows` (tham chiếu `data-model.md`) trong `frontend/static/dataset-splits.js`
- [X] T015 [US3] Truyền `split_profiles` từ `backend/studio.py` sang `frontend/templates/studio/dataset.html` và kiểm thử tích hợp trong `tests/test_studio_kaggle.py`

**Checkpoint**: Cả 3 User Story hoạt động hoàn chỉnh và cập nhật trực tiếp trên giao diện.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Chạy toàn bộ bộ kiểm thử xác minh và đồng bộ tài liệu dự án theo Constitution Mục X.

- [X] T016 [P] Cập nhật hướng dẫn chia tập dữ liệu huấn luyện trong `README.md` và ghi nhận kết quả kiểm chứng vào `PROGRESS.md`
- [X] T017 Chạy toàn bộ kiểm thử Python (`unittest`) và Node (`node --test`) theo `specs/002-training-dataset-splits/quickstart.md` để xác nhận xanh 100%

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Chạy ngay lập tức.
- **Foundational (Phase 2)**: Phụ thuộc Phase 1 — chặn toàn bộ các User Story cho tới khi `evaluation/temporal.py` xanh kiểm thử.
- **User Stories (Phase 3 → Phase 4 → Phase 5)**: Thực hiện tuần tự theo độ ưu tiên P1 → P2 → P3 (do cùng chạm `backend/studio.py`, `frontend/templates/studio/dataset.html` và `tests/test_studio_kaggle.py`).
- **Polish (Phase 6)**: Thực hiện sau khi hoàn tất cả 3 User Story.

### Parallel Opportunities

- Trong **US1**: `T004` (`tests/test_studio_kaggle.py`) và `T005` (`frontend/static/style.css`) độc lập tệp.
- Trong **US2**: `T007` (`tests/test_temporal_splits.py`) và `T009` (`scripts/train_lstm.py`) độc lập với `backend/studio.py`.
- Trong **US3**: `T011`/`T013` (`backend/dataset_profile.py`) và `T012`/`T014` (`frontend/static/dataset-splits.js`, `tests/test_dataset_splits.cjs`) hoàn toàn độc lập tệp, có thể phát triển song song trước khi nối tại `T015`.

---

## Parallel Example: User Story 3

```bash
# Viết kiểm thử song song cho backend bucket và frontend JS:
Task T011: "Viết kiểm thử trích xuất bucket Parquet/CSV trong tests/test_temporal_splits.py"
Task T012: "Viết kiểm thử Node.js cho xem trước phân tập trong tests/test_dataset_splits.cjs"

# Triển khai song song hai nhánh độc lập:
Task T013: "Triển khai parquet_split_buckets và csv_split_buckets trong backend/dataset_profile.py"
Task T014: "Triển khai logic xem trước phân tập trong frontend/static/dataset-splits.js"
```

---

## Implementation Strategy

### MVP First (User Story 1)

1. Hoàn tất Phase 1 + Phase 2 (`evaluation/temporal.py`).
2. Hoàn tất Phase 3 (US1) để người dùng nhìn thấy cấu trúc 3 tập rõ ràng trên biểu mẫu.
3. Mở rộng sang US2 (xử lý gửi biểu mẫu & huấn luyện cục bộ/Kaggle) và US3 (thống kê xem trước mẫu/nhãn thời gian thực).
