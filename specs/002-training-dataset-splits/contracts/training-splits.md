# Contracts: Giao diện, Endpoint và CLI Chia tập dữ liệu huấn luyện

## 1. Giao diện Web (`GET /datasets/<key>`)

Trong mục **Khởi chạy huấn luyện** (`frontend/templates/studio/dataset.html`):
- Hiển thị nhóm **Chia tập dữ liệu theo thời gian** gồm 3 ô nhập tỷ lệ phần trăm:
  - `input[name="train-pct"]` — **Training Set (%)** (mặc định `60` cho `v4finbench`, `70` cho CSV tải lên)
  - `input[name="val-pct"]` — **Validation Set (%)** (mặc định `20` cho `v4finbench`, `15` cho CSV tải lên)
  - `input[name="test-pct"]` — **Testing Set (%)** (mặc định `20` cho `v4finbench`, `15` cho CSV tải lên)
- Hiển thị trực quan 3 thẻ **Training Set**, **Validation Set**, **Testing Set**:
  - Nêu rõ vai trò của từng tập.
  - Hiển thị phạm vi thời gian (`start_date – end_date`) tương ứng.
  - Khi dữ liệu có sẵn trên máy (`split_profiles` có bucket cho tác vụ đang chọn): hiển thị số mẫu cửa sổ, tỷ trọng thực tế `%`, số nhãn dương/âm của từng tập, số mẫu bị loại ở vùng biên kỳ nhãn, và cảnh báo tức thì nếu tổng tỷ lệ khác `100%` hoặc có tập thiếu một trong hai nhãn `0/1`.
  - Khi dữ liệu chỉ gắn trên Kaggle Cloud (chưa có tệp Parquet cục bộ): hiển thị khoảng năm ước tính và ghi chú mốc cắt thực tế sẽ được tính tự động trên Kaggle theo đúng tỷ lệ đã chọn.

## 2. Biểu mẫu khởi chạy huấn luyện (`POST /train/<key>`)

- **Chế độ tỷ lệ phần trăm (mặc định từ giao diện)**:
  - Nhận `train-pct`, `val-pct`, `test-pct` (tổng bằng `100`, mỗi giá trị trong `[1, 98]`).
  - Với CSV tải lên hoặc V4FinBench có tệp Parquet cục bộ (khi `max-companies == 0`): quy đổi sang `(validation_start, test_start, observed_through)` và kiểm tra đủ hai nhãn `{0, 1}` cho cả 3 tập ngay trước khi tạo tác vụ; nếu vi phạm thì báo toast lỗi và quay lại `/datasets/<key>`.
  - Truyền `--split-ratios <train> <val> <test>` (kèm các mốc ngày đã giải quyết nếu không dùng `max-companies > 0`) tới `scripts.train_lstm`.
- **Chế độ mốc ngày trực tiếp (tương thích ngược)**:
  - Khi không gửi `train-pct / val-pct / test-pct`, tiếp tục chấp nhận `validation-start`, `test-start`, `observed-through` như hợp đồng hiện hành.

## 3. CLI Huấn luyện (`python -m scripts.train_lstm`) và `config.json`

- Tham số mới: `--split-ratios TRAIN_PCT VAL_PCT TEST_PCT` (ba số thực dương có tổng bằng `100`).
- Ràng buộc đối loại trừ: với `--csv` hoặc `--v4finbench`, người gọi cung cấp hoặc bộ 3 ngày (`--validation-start`, `--test-start`, `--observed-through`) hoặc `--split-ratios` (riêng `--v4finbench` nếu bỏ trống cả hai sẽ dùng `DEFAULT_DATES`).
- Đầu ra `config.json`: luôn lưu `validation_start`, `test_start`, `observed_through`, `samples` (`train`, `validation`, `test`), `excluded_label_windows`, và bổ sung trường `"split_ratios": {"train": ..., "validation": ..., "test": ...}` khi chạy bằng tỷ lệ phần trăm.
