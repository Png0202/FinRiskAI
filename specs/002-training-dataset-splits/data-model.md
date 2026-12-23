# Data Model: Chia tập dữ liệu Training, Validation và Testing

## 1. `SplitRatioInput`

Cấu hình tỷ lệ phần trăm do người dùng nhập trong mục **Khởi chạy huấn luyện**.

| Field | Type | Constraints |
| --- | --- | --- |
| `train_pct` | `float` | Bắt buộc, số hữu hạn trong khoảng `[1, 98]`, tổng `train_pct + val_pct + test_pct == 100` (sai số dấu phẩy động `<= 1e-6`). |
| `val_pct` | `float` | Bắt buộc, số hữu hạn trong khoảng `[1, 98]`, tổng `train_pct + val_pct + test_pct == 100` (sai số dấu phẩy động `<= 1e-6`). |
| `test_pct` | `float` | Bắt buộc, số hữu hạn trong khoảng `[1, 98]`, tổng `train_pct + val_pct + test_pct == 100` (sai số dấu phẩy động `<= 1e-6`). |

## 2. `SplitBucket`

Đơn vị tổng hợp gọn theo ngày quan sát, ngày kết thúc nhãn và độ sâu lịch sử của doanh nghiệp để tính nhanh phân tập cho mọi `window_size` (`1..60`).

| Field | Type | Constraints |
| --- | --- | --- |
| `as_of_date` | `date` (`YYYY-MM-DD`) | Ngày quan sát đặc trưng, bắt buộc `< label_end_date`. |
| `label_end_date` | `date` (`YYYY-MM-DD`) | Ngày kết thúc kỳ quan sát nhãn, bắt buộc `> as_of_date`. |
| `seq_len` | `int` | Thứ tự quan sát theo thời gian của doanh nghiệp tính đến dòng này, giới hạn trong `[1, 60]`. |
| `total` | `int` | Tổng số quan sát có nhãn hợp lệ trong bucket, `total == positive + negative >= 1`. |
| `positive` | `int` | Số quan sát nhãn `1`, `>= 0`. |
| `negative` | `int` | Số quan sát nhãn `0`, `>= 0`. |

## 3. `ResolvedSplitSummary`

Kết quả quy đổi từ `SplitRatioInput` và `window_size` sang ba tập theo thời gian.

| Field | Type | Constraints |
| --- | --- | --- |
| `validation_start` | `date` (`YYYY-MM-DD`) | Mốc bắt đầu Validation Set, thỏa `validation_start < test_start <= observed_through`. |
| `test_start` | `date` (`YYYY-MM-DD`) | Mốc bắt đầu Testing Set, thỏa `validation_start < test_start <= observed_through`. |
| `observed_through` | `date` (`YYYY-MM-DD`) | Ngày kết thúc nhãn muộn nhất trong tập cửa sổ hợp lệ. |
| `total_windows` | `int` | Tổng số cửa sổ có nhãn trước khi lọc biên, `== retained_windows + excluded_windows`. |
| `retained_windows` | `int` | Tổng số cửa sổ giữ lại trong 3 tập, `> 0`. |
| `excluded_windows` | `int` | Số cửa sổ bị loại do `label_end_date` chạm/vượt ranh giới tập kế tiếp, `>= 0`. |
| `splits` | `dict[str, SplitPartitionStats]` | Gồm đúng 3 khóa `'train'`, `'validation'`, `'test'`. |

## 4. `SplitPartitionStats`

Thống kê chi tiết của từng tập (`Training Set`, `Validation Set`, `Testing Set`).

| Field | Type | Constraints |
| --- | --- | --- |
| `start_date` | `date` (`YYYY-MM-DD`) | Ngày `as_of_date` sớm nhất trong tập, `<= end_date`. |
| `end_date` | `date` (`YYYY-MM-DD`) | Ngày `as_of_date` muộn nhất trong tập, `>= start_date`. |
| `samples` | `int` | Số lượng cửa sổ hợp lệ trong tập, `>= 1` khi quy đổi thành công; để huấn luyện hợp lệ cần `positive >= 1` và `negative >= 1`. |
| `actual_pct` | `float` | Tỷ trọng thực tế `100 * samples / retained_windows` trong khoảng `(0, 100)`. |
| `positive` | `int` | Số cửa sổ nhãn dương (`1`), `>= 0`. |
| `negative` | `int` | Số cửa sổ nhãn âm (`0`), `>= 0`. |
