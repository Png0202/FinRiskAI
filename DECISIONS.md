# Quyết định về cấu trúc

- Dùng bố cục theo mục 9 của kế hoạch Word. Đặt mã triển khai ở các thư mục chức năng cấp gốc và giữ các tên import cũ làm điểm chuyển tiếp.
- Đặt LSTM trong `models/baselines/`. Các nhánh VMD, fuzzy, Transformer, hybrid và phần giải thích có vị trí riêng cho các thí nghiệm sau.
- Giữ Flask/Jinja cho dashboard hiện có. Việc chuyển framework và việc thêm Rust sẽ được xem xét riêng khi bắt đầu hạng mục tương ứng.
