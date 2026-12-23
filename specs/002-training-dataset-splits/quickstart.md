# Quickstart Validation: Chia tập dữ liệu Training, Validation và Testing

## 1. Chạy kiểm thử tự động

Từ thư mục gốc `FinRiskAI` trên PowerShell:

```powershell
# Kiểm thử Python (bao gồm thuật toán chia tập theo tỷ lệ thời gian, Studio form và Kaggle kernel args)
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Kiểm thử JavaScript bằng Node test runner (công thức metrics + logic xem trước chia tập trên trình duyệt)
node --test tests/test_confusion_metrics.cjs tests/test_dataset_splits.cjs
```

Kỳ vọng: Toàn bộ các bài kiểm thử Python và Node đều `OK / pass` với mã thoát `0`.

## 2. Kiểm tra trực quan trên Studio

1. Khởi chạy ứng dụng cục bộ:
   ```powershell
   & .\.venv\Scripts\python.exe -m backend.app
   ```
2. Mở `http://127.0.0.1:5000/datasets/v4finbench` và cuộn tới **Khởi chạy huấn luyện**:
   - Xác nhận xuất hiện 3 ô nhập **Training Set (%)**, **Validation Set (%)**, **Testing Set (%)** (mặc định `60 / 20 / 20`, tổng `100%`) và 3 thẻ tóm tắt tương ứng.
   - Đổi `Training Set (%)` thành `70`, `Validation Set (%)` thành `15`, `Testing Set (%)` thành `15` và quan sát khoảng ngày, số mẫu, nhãn dương/âm cập nhật tức thì (kèm cảnh báo nếu một tập có `0` nhãn dương).
   - Nhập tổng khác `100%` (ví dụ `70 / 20 / 20`) và xác nhận cảnh báo tổng tỷ lệ xuất hiện ngay lập tức.
3. Tải lên một tệp CSV hợp lệ tại `/datasets`, mở trang chi tiết CSV đó và thử khởi chạy huấn luyện với tỷ lệ hợp lệ để xác nhận tiến trình nhận đúng mốc chia thời gian.
