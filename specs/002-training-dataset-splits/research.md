# Research: Chia tập dữ liệu Training, Validation và Testing theo tỷ lệ thời gian

## Decision 1: Quy đổi tỷ lệ phần trăm (`%`) sang mốc thời gian chống rò rỉ nhãn

- **Decision**: Tìm cặp mốc ngày theo thứ tự thời gian `(validation_start, test_start)` trên tập các ngày quan sát duy nhất (`as_of_date`) sao cho cả ba tập sau khi lọc chồng lấn kỳ nhãn (`label_end_date < mốc kế tiếp`) đều khác rỗng và tối thiểu hóa sai số tuyệt đối $L_1$:
  $$E = \left|\frac{n_{\text{train}}}{S} - p_{\text{train}}\right| + \left|\frac{n_{\text{val}}}{S} - p_{\text{val}}\right| + \left|\frac{n_{\text{test}}}{S} - p_{\text{test}}\right|$$
  với $S = n_{\text{train}} + n_{\text{val}} + n_{\text{test}}$, hoàn toàn không sử dụng giá trị nhãn `0/1` khi chọn mốc cắt.
- **Rationale**: Tuân thủ nghiêm ngặt Hiến chương FinRiskAI Mục III (cấm chia ngẫu nhiên theo dòng và cấm nhìn trước nhãn tập kiểm định/kiểm tra khi chọn ranh giới). Việc tối ưu trên số mẫu thực giữ lại sau lọc biên tránh được lỗi chọn mốc khiến tập Validation bị rỗng do toàn bộ mẫu bị loại vì kỳ nhãn kéo dài sang tập Test.
- **Alternatives considered**:
  - *Chia ngẫu nhiên theo dòng (`random split`)*: Bị loại vì vi phạm trực tiếp Mục III của Constitution (rò rỉ thông tin kinh tế vĩ mô và lịch sử doanh nghiệp từ tương lai về quá khứ).
  - *Lấy phân vị thô trên `as_of_date` trước khi trừ vùng đệm kỳ nhãn*: Bị loại vì trên dữ liệu năm dự báo trước 1–5 năm (như V4FinBench), năm cuối trước ranh giới bị loại ở biên có thể làm tập Validation rỗng hoặc lệch xa tỷ lệ người dùng nhập.

## Decision 2: Thống kê xem trước tức thì bằng bảng gộp bucket có bộ nhớ đệm

- **Decision**: Trích xuất bảng gộp gọn theo `(as_of_date, label_end_date, seq_len)` với `seq_len = min(thứ_tự_quan_sát_của_doanh_nghiệp, 60)` bằng DuckDB (cho Parquet V4FinBench cục bộ) và bộ đọc CSV (cho dữ liệu tải lên), lưu đệm theo `(path, mtime_ns, size)` rồi truyền xuống trình duyệt để tính toán trực tiếp khi người dùng đổi tỷ lệ `%`, độ dài cửa sổ hoặc kỳ dự báo.
- **Rationale**: Tệp `company_years_h2.parquet` nặng ~820 MB (996.500 dòng, 143 cột). Chỉ chiếu 3 cột khóa/năm/nhãn bằng DuckDB và gom thành ~200 dòng bucket giúp thời gian phản hồi giao diện đạt tức thì (`< 5 ms` trên trình duyệt) và khớp chính xác 100% với hàm `build_windows` + `split_windows` khi huấn luyện.
- **Alternatives considered**:
  - *Gọi API máy chủ đọc lại toàn bộ `Observation` mỗi lần gõ phím*: Bị loại vì gây trễ lớn và tốn bộ nhớ trên bộ dữ liệu gần 1 triệu dòng.

## Decision 3: Tương thích ngược trên biểu mẫu huấn luyện, CLI và Kaggle Kernel

- **Decision**: Bổ sung `--split-ratios TRAIN VAL TEST` vào `scripts/train_lstm.py` và hỗ trợ đồng thời bộ tham số `train-pct / val-pct / test-pct` (giao diện chính) lẫn `validation-start / test-start / observed-through` (hợp đồng tương thích ngược) tại `POST /train/<key>`. Ghi nhận cả `split_ratios` và ba mốc ngày thực tế vào `config.json`.
- **Rationale**: Đảm bảo cả luồng chạy cục bộ lẫn luồng đẩy kernel lên Kaggle Cloud (kể cả khi máy cục bộ chưa tải Parquet của kỳ dự báo đã chọn) đều tự động tính đúng mốc cắt trên dữ liệu thực tế, đồng thời không phá vỡ các bài kiểm thử và tập lệnh hiện có (Constitution Mục IV & VII).
- **Alternatives considered**:
  - *Xóa bỏ hoàn toàn tham số mốc ngày ở tầng CLI/API*: Bị loại vì làm gãy khả năng tái lập chính xác bằng mốc ngày cố định và phá vỡ hợp đồng kiểm thử hiện hành.
