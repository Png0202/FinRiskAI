# Kế hoạch FinRisk AI trong 15 tuần

## Mục tiêu và phạm vi

Xây dựng ứng dụng web cảnh báo sớm rủi ro theo doanh nghiệp và thời điểm dự báo. Bản MVP hiển thị điểm rủi ro, nhóm cảnh báo, xu hướng và các yếu tố đóng góp vào dự báo. PyTorch là framework huấn luyện và suy luận. Nhóm gồm hai thành viên, ký hiệu A và B cho đến khi phân công chính thức.

Dữ liệu hybrid tạm được hiểu là kết hợp báo cáo tài chính với chuỗi thời gian thị trường hoặc chỉ báo vĩ mô. Tuần 1–2 xác nhận nguồn, quyền sử dụng, phạm vi và độ phủ nhãn. Đề xuất dự báo một sự kiện khó khăn tài chính có thể kiểm chứng trong 12 tháng. Chốt định nghĩa sự kiện, thời hạn và tần suất dự báo sau khi kiểm tra dữ liệu. Nếu chưa có nhãn sự kiện phù hợp, ghi rõ nhãn thay thế và giới hạn của bản demo.

## Cấu trúc dự án

[Cây thư mục trong README](README.md#cây-thư-mục) mô tả bố cục hiện tại. `preprocessing/` chuẩn bị dữ liệu, `models/` chứa các nhánh mô hình, `evaluation/` chia tập và đánh giá, `explainability/` dành cho giải thích. `backend/` và `frontend/` chứa dashboard Flask/Jinja đang chạy. FastAPI và React là định hướng trong kế hoạch triển khai.

## Phân công và mốc bàn giao

| Tuần | Thành viên A | Thành viên B | Kết quả cần kiểm tra |
| --- | --- | --- | --- |
| 1 | Xác định sự kiện rủi ro, thời hạn và tiêu chí đánh giá | Xác minh môi trường, chuẩn bị đặc tả API | Phạm vi MVP và danh sách công cụ cần duyệt |
| 2 | Khảo sát nguồn tài chính và nhãn | Khảo sát nguồn bổ sung, khóa ghép và quyền sử dụng | Từ điển dữ liệu và mẫu ghép có ngày công bố |
| 3 | Làm sạch, dựng nhãn và kiểm tra độ phủ | Xây pipeline nạp, ghép và kiểm tra schema | Pipeline chạy lại được trên mẫu |
| 4 | Xây baseline hồi quy logistic | Thêm kiểm tra chia tập theo thời gian và dashboard mẫu | Báo cáo baseline và giao diện dùng dữ liệu mẫu |
| 5 | Dựng Transformer nhỏ cho chuỗi thời gian | Đo thời gian chạy và kiểm thử đầu vào | Transformer chạy trên tập mẫu |
| 6 | Tích hợp VMD theo cửa sổ lịch sử | Kiểm thử cửa sổ và đo chi phí tính toán | So sánh có và không có VMD |
| 7 | Thiết kế lớp fuzzy và các hàm thuộc cho tỷ số tài chính | Kiểm thử biên hàm thuộc và theo dõi thí nghiệm | Mô hình fuzzy tích hợp và chạy được |
| 8 | Huấn luyện mô hình hybrid, đánh giá loại bỏ từng thành phần | Hoàn thiện cấu hình tái lập thí nghiệm | Bảng so sánh cùng tập validation |
| 9 | Hiệu chỉnh xác suất và chọn ngưỡng cảnh báo | Tích hợp API dự báo với dashboard | Luồng truy vấn theo doanh nghiệp và ngày |
| 10 | Tích hợp Integrated Gradients cho mô hình PyTorch | Hiển thị yếu tố đóng góp và xử lý thiếu dữ liệu | Cảnh báo kèm giải thích cho một dự báo |
| 11 | Kiểm tra độ ổn định của giải thích | Hoàn thiện xu hướng, bộ lọc và thông báo lỗi | MVP chạy xuyên suốt trên dữ liệu mẫu |
| 12 | Khóa mô hình và ngưỡng, đánh giá trên tập test | Kiểm thử API, dashboard và đo độ trễ | Báo cáo đánh giá cuối kỳ |
| 13 | Phân tích lỗi theo nhóm doanh nghiệp và giai đoạn | Sửa lỗi tích hợp, kiểm thử hồi quy | Bản ứng viên trình diễn |
| 14 | Viết mô tả mô hình và giới hạn dữ liệu | Viết hướng dẫn chạy và chuẩn bị kịch bản demo | Thành viên còn lại tái lập được bản demo |
| 15 | Hoàn thiện báo cáo và kết quả thí nghiệm | Tổng duyệt và bàn giao ứng dụng | Demo, mã nguồn và tài liệu bàn giao |

## Đánh giá và điều kiện nghiệm thu

- Ghép dữ liệu theo ngày thông tin thực sự có sẵn. VMD chỉ dùng cửa sổ đến thời điểm dự báo. Fit chuẩn hóa trên tập train và loại mẫu có cửa sổ nhãn vượt ranh giới phân tập. Ghi rõ cách xử lý các mẫu chưa đủ thời gian quan sát nhãn.
- Dùng PR-AUC làm chỉ số chính. Báo cáo thêm recall và precision tại ngưỡng đã chọn, số cảnh báo sai, thời gian báo trước và Brier score nếu đầu ra biểu diễn xác suất. Chọn cấu hình và ngưỡng trên validation, rồi đánh giá trên tập test đã khóa.
- So sánh baseline, Transformer, Transformer + VMD và mô hình đầy đủ trên cùng cách chia tập. Chọn mô hình trình diễn theo kết quả, chi phí chạy và độ ổn định của giải thích.
- Nghiệm thu khi một thành viên có thể làm theo tài liệu để chạy lại pipeline và mở dashboard, tra cứu một doanh nghiệp theo ngày, xem cảnh báo và giải thích, đồng thời kiểm tra được báo cáo đánh giá.
- Ưu tiên chạy thử CPU trên dữ liệu mẫu. Chỉ cân nhắc tài nguyên GPU bên ngoài sau khi đo thời gian chạy và được duyệt. Mọi cài đặt và thay đổi cấu hình hệ thống cần xác nhận trước.
