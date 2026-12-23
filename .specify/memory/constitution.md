<!--
Sync Impact Report
Version change: unratified scaffold → 1.0.0 (initial adoption, 2026-12-05)
Modified principles: none. Replaced the five scaffold placeholders with 12 principles:
  Evidence-Based Research, Data Integrity, Prevention of Data Leakage,
  Scientific Reproducibility, Financial Correctness, Model Explainability,
  Modular Architecture, Testing and Validation, Real Data First,
  Documentation Synchronization, Security and Privacy, Multi-Agent Collaboration.
Added sections: Phạm vi nghiên cứu và ràng buộc kỹ thuật,
  Quy trình phát triển và nghiệm thu, Governance (amendments and compliance).
Removed sections: none. Removed scaffold examples and placeholder text.
Template impact: plan reads this Constitution at runtime. Specs and tasks must
  carry applicable acceptance checks. Versioned templates are unchanged.
Follow-up TODOs: none for Constitution fields. DECISIONS.md records ≤ 0.6 while
  the V4FinBench paper states < 0.6. The released main_label is authoritative for
  the FinRiskAI benchmark. Reconcile the boundary before reconstructing labels.
-->
# FinRiskAI Constitution

## Core Principles

### I. Evidence-Based Research

Mỗi thí nghiệm PHẢI ghi câu hỏi, giả thuyết, nguồn phương pháp, giao thức đối sánh
và tiêu chí đánh giá trước khi xem tập test. Báo cáo PHẢI liên kết kết luận với
kết quả có thể kiểm chứng, nêu giới hạn và lưu cả kết quả bất lợi cho giả thuyết.
Khi đánh giá mô hình đề xuất, PHẢI đối sánh với LSTM và kiểm tra bằng cách lần lượt
bỏ các thành phần liên quan trên cùng giao thức để đo đóng góp của từng thành phần.

### II. Data Integrity

Dữ liệu gốc PHẢI được giữ nguyên. Mỗi bộ dữ liệu PHẢI có nguồn, phiên bản hoặc
checksum, quyền sử dụng và từ điển trường. Pipeline PHẢI xác thực schema, kiểu dữ
liệu, khóa doanh nghiệp–kỳ, giá trị nhãn, đơn vị và mốc thời gian trước khi huấn
luyện. Quy tắc xử lý bản ghi trùng, thiếu và ngoại lệ PHẢI xác định được khi chạy
lại. Báo cáo chất lượng PHẢI ghi số bản ghi bị ảnh hưởng và phân bố nhãn, dữ liệu
thiếu theo kỳ và phân tập. [Quy ước dữ liệu](../../data/README.md)

### III. Prevention of Data Leakage

Mọi đặc trưng PHẢI có bằng chứng hoặc giả định được ghi rõ về thời điểm sẵn có.
Ghép dữ liệu PHẢI dùng thông tin sẵn có tại mốc dự báo. Nếu benchmark chỉ có năm
tài chính, báo cáo PHẢI ghi mốc ngày quy ước và giới hạn của nó đối với dữ liệu
theo ngày công bố. Cửa sổ đặc trưng, kể cả phân rã VMD, PHẢI chỉ dùng lịch sử của
cùng doanh nghiệp đến mốc dự báo. Nhãn tương lai, biến dẫn xuất từ nhãn và thông
tin công bố sau mốc dự báo bị cấm dùng làm đầu vào.

PHẢI chia train, validation và test theo thứ tự thời gian, loại mẫu có kỳ nhãn
chưa kết thúc trước ranh giới phân tập kế tiếp hoặc vượt ngày cuối quan sát.
Điền khuyết, winsorization, chuẩn hóa, lựa chọn đặc trưng dựa trên dữ liệu và lấy
mẫu lại PHẢI được học hoặc thực hiện trong tập train. PHẢI dùng validation để
chọn cấu hình, checkpoint và ngưỡng tối ưu F1. Tập test được khóa đến lần đánh
giá cuối với cấu hình, checkpoint và ngưỡng đã chốt.

### IV. Scientific Reproducibility

Mỗi lần chạy dùng làm bằng chứng PHẢI lưu revision mã, định danh dữ liệu và kỳ
dự báo, danh sách và thứ tự đặc trưng, các mốc chia tập, seed, cấu hình tiền xử lý
và huấn luyện, phiên bản Python/PyTorch và phụ thuộc, thiết bị cùng lệnh chạy
hoặc định danh lần chạy Kaggle. PHẢI lưu checkpoint, cấu hình, lịch sử và metrics
cùng mã định danh lần chạy. Thành viên còn lại PHẢI có thể tái lập kết quả dùng
để nghiệm thu theo hướng dẫn và sai số đã công bố. [Hướng dẫn chạy](../../README.md)

### V. Financial Correctness

`main_label` trong V4FinBench PHẢI được diễn giải là nhãn **kiệt quệ tài chính**
theo tiêu chí kết hợp về khả năng thanh toán, khả năng sinh lời và thanh khoản.
Báo cáo, giao diện và tài liệu PHẢI nêu đúng nhãn và kỳ dự báo. Thuật ngữ **phá
sản pháp lý** chỉ được dùng với sự kiện có nhãn riêng và bằng chứng pháp lý độc
lập. Điểm mô hình chỉ được trình bày như tín hiệu cảnh báo theo định nghĩa và
phạm vi dữ liệu đã kiểm chứng. [Bài báo V4FinBench, §3.2–3.3](https://arxiv.org/html/2605.10896v1#S3.SS2)

Mọi tỷ số tự tính PHẢI ghi công thức, đơn vị, kỳ kế toán và quy tắc xử lý mẫu số
bằng không, số âm hoặc dữ liệu thiếu. Đối sánh V4FinBench PHẢI dùng `main_label`
từ bản phát hành. Nếu tái dựng nhãn, PHẢI đối chiếu định nghĩa, kiểm tra trường
hợp đúng biên, so sánh với nhãn phát hành và ghi mọi sai khác. [Từ điển cột](../../data/metadata/column_descriptions.md)

### VI. Model Explainability

Mỗi cảnh báo của mô hình dùng để nghiệm thu PHẢI truy được đến phiên bản mô hình,
ngày dự báo, kỳ dự báo và các chỉ tiêu hoặc luật mờ có ảnh hưởng. Phần giải thích
PHẢI nêu chiều đóng góp khi phương pháp hỗ trợ, dữ liệu thiếu có liên quan và
giới hạn của diễn giải. Đóng góp được mô tả theo tác động lên dự báo của mô hình.
Trước nghiệm thu, PHẢI kiểm tra độ ổn định của giải thích trên các trường hợp
đại diện, gồm cả dự báo sai và trường hợp thiếu dữ liệu.

### VII. Modular Architecture

PHẢI đặt mã theo ranh giới chức năng hiện tại. `preprocessing/` chuẩn bị dữ
liệu và cửa sổ, `models/` chứa mô hình, `evaluation/` chia tập và tính metrics,
`explainability/` chứa phần diễn giải, `backend/` và `frontend/` phục vụ
Flask/Jinja. PHẢI giữ hợp đồng nhập dữ liệu, đầu ra và các điểm chuyển tiếp
`api/`, `src/finrisk/` khi mở rộng. Thay đổi kiến trúc hoặc hợp đồng tương thích
PHẢI được review và ghi quyết định cùng kế hoạch chuyển đổi trước khi thực hiện.
[Cấu trúc hiện hành](../../README.md#cây-thư-mục) · [Quyết định kỹ thuật](../../DECISIONS.md)

### VIII. Testing and Validation

Mỗi thay đổi PHẢI khai báo tiêu chí chấp nhận, chạy các kiểm tra phù hợp và lưu
lệnh cùng kết quả trước khi đánh dấu hoàn thành. Thay đổi pipeline PHẢI kiểm tra
schema, biên thời gian, kỳ nhãn và tính toán chỉ số. Thay đổi Studio/Kaggle PHẢI
kiểm thử hợp đồng đầu vào, trạng thái lỗi và đồng bộ kết quả có liên quan. PHẢI
bổ sung kiểm thử hồi quy khi bộ kiểm thử hiện có chưa bao phủ lỗi đã sửa hoặc
hành vi trọng yếu bị thay đổi. Kết quả kiểm thử mô phỏng PHẢI được ghi rõ là mô
phỏng. [Bộ kiểm thử hiện tại](../../README.md#kiểm-thử)

### IX. Real Data First

Kết luận nghiên cứu và nghiệm thu mô hình PHẢI dựa trên dữ liệu thực có nguồn gốc
và quyền sử dụng xác minh được. Dữ liệu tổng hợp và mock chỉ được dùng cho kiểm
thử luồng, ví dụ minh họa và tái hiện lỗi. Báo cáo và giao diện PHẢI đánh dấu đầu
ra mô phỏng. CSV doanh nghiệp Việt Nam chỉ được dùng để kiểm chứng mở rộng sau
khi xác minh định nghĩa nhãn, đơn vị, kỳ kế toán và độ phủ. Kết quả mở rộng PHẢI
được báo cáo riêng theo nguồn và giao thức.

### X. Documentation Synchronization

Thay đổi ảnh hưởng tới cách chạy, cấu trúc, dữ liệu, mô hình hoặc quy trình PHẢI
cập nhật tài liệu liên quan trong cùng bộ thay đổi. `README.md` ghi hướng dẫn
chạy và kiểm thử, `ENVIRONMENT.md` ghi môi trường, metadata ghi định nghĩa dữ
liệu, `DECISIONS.md` ghi quyết định, `PROJECT_PLAN.md` và `TASKS.md` ghi kế
hoạch và phân công, `PROGRESS.md` ghi kết quả và bằng chứng kiểm chứng. Khi dùng
Spec Kit, PHẢI liên kết tài liệu theo tính năng trong `specs/` với hồ sơ dự án
khi hai bên cùng mô tả một thay đổi. [Bối cảnh dự án](../../PROJECT_CONTEXT.md)

### XI. Security and Privacy

PHẢI giới hạn quyền truy cập và chỉ xử lý dữ liệu cần cho mục đích đã được cho
phép. Bí mật Flask và thông tin xác thực Kaggle PHẢI được lưu trong môi trường
cục bộ hoặc công cụ quản lý xác thực. Cấm đưa bí mật và dữ liệu hạn chế vào Git,
log, báo cáo hoặc nội dung gửi cho agent. Luồng tải CSV PHẢI xác thực nội dung,
giới hạn kích thước và bảo vệ yêu cầu thay đổi trạng thái. Chỉ được gửi CSV đã
chọn lên Kaggle khi người dùng xác nhận và quyền sử dụng cho phép. Kernel huấn
luyện PHẢI ở chế độ riêng tư. V4FinBench công khai được gắn qua `dataset_sources`.
[Luồng huấn luyện Kaggle](../../README.md#huấn-luyện-trên-kaggle-cloud)

### XII. Multi-Agent Collaboration

Codex phụ trách phát triển chính và kỹ thuật AI. Antigravity tham gia phát triển
và review chéo. Trước khi thực hiện, mỗi agent PHẢI đọc `PROJECT_CONTEXT.md` và
`TASKS.md`, đọc `DECISIONS.md` trước khi thay đổi kiến trúc và xác nhận phần
việc được giao. Agent PHẢI giữ nguyên tệp đã giao cho bên khác và thay đổi chưa
commit của cộng tác viên. Bàn giao PHẢI ghi người phụ trách, tệp liên quan, bằng
chứng kiểm thử và phần còn mở. `.agents/messages.jsonl` là bản ghi bàn giao của
repo. Khi dùng AgentBridge MCP để trao đổi hoặc review, chỉ gửi nội dung được
phép chia sẻ và ghi lại kết luận cần lưu vào hồ sơ repo. Thay đổi PHẢI được
review chéo và chỉ được merge sau khi người dùng phê duyệt. [Quy ước cộng tác](../../AGENTS.md)

## Phạm vi nghiên cứu và ràng buộc kỹ thuật

- Sản phẩm là **FinRisk AI Web Application** cho cảnh báo sớm kiệt quệ tài chính
  doanh nghiệp. Nhóm có **2 thành viên** và kế hoạch thực hiện **15 tuần**.
- Benchmark chính là **V4FinBench**, dùng `company_years_h2.parquet`,
  `main_label` và kỳ dự báo **1 năm** (`h=1`). `h1` tương ứng kỳ hiện tại
  (`h=0`). Giao thức chia theo thời gian của FinRiskAI PHẢI được ghi trong báo
  cáo để các kết quả được đối sánh trên cùng các mốc và quy tắc chọn mẫu.
- **PyTorch** là framework học máy. **LSTM** (`RiskLSTM`) là baseline hiện có.
  **VMD + Fuzzy + Transformer + XAI** là kiến trúc nghiên cứu đề xuất. Backend
  hiện tại là **Flask** với giao diện Jinja. **Kaggle** là môi trường huấn luyện
  cloud của dự án.
- Thước đo chính là **PR-AUC (Average Precision)**, **Recall** và **F1-Score**.
  Báo cáo PHẢI kèm Precision, Brier score, ma trận nhầm lẫn và số mẫu theo nhãn
  để đọc kết quả trong bối cảnh mất cân bằng lớp. [Kế hoạch 15 tuần](../../PROJECT_PLAN.md)
  · [Quyết định đối sánh](../../DECISIONS.md)
  · [Tệp và kỳ dự báo V4FinBench](https://github.com/genwro-ai/V4FinBench#public-data)

## Quy trình phát triển và nghiệm thu

- Trước triển khai, PHẢI ghi phạm vi, người phụ trách, tiêu chí nghiệm thu và
  nguyên tắc áp dụng. Với Spec Kit, `spec.md` PHẢI nêu tiêu chí có thể kiểm tra,
  `plan.md` PHẢI có mục **Constitution Check** trước nghiên cứu và sau thiết kế,
  và `tasks.md` PHẢI có nhiệm vụ kiểm chứng tương ứng.
- Trước khi chốt kết quả thực nghiệm, PHẢI ghi rõ phiên bản dữ liệu, tỷ lệ nhãn
  và thiếu theo năm, cách chống rò rỉ, cấu hình đối sánh và phạm vi kiểm chứng.
  Báo cáo PHẢI phân biệt kết quả trên dữ liệu thực, kiểm thử mô phỏng và mục mới
  ở mức kế hoạch. Dùng cùng kỳ dự báo, quy tắc lọc mẫu và mốc chia cho các mô hình
  được so sánh trực tiếp.
- Khi nghiệm thu, người review PHẢI kiểm tra bằng chứng ở tiêu chí liên quan.
  Nghiệm thu cuối dự án yêu cầu thành viên còn lại chạy lại pipeline theo hướng
  dẫn, mở Studio, tra cứu cảnh báo và phần giải thích, rồi đối chiếu kết quả với
  báo cáo. Tiến độ PHẢI ghi kết quả đã xác minh, vướng mắc và việc tiếp theo.
  [Tiêu chí nghiệm thu](../../PROJECT_PLAN.md#đánh-giá-và-điều-kiện-nghiệm-thu)
  · [Tiến độ hiện tại](../../PROGRESS.md)

## Governance

- Constitution là chuẩn kiểm tra tuân thủ cho nghiên cứu, đặc tả, kế hoạch
  và review của FinRiskAI. Người review PHẢI nêu nguyên tắc liên quan, bằng
  chứng và sai lệch. Hạng mục có sai lệch chưa giải quyết PHẢI giữ trạng thái
  mở đến khi đáp ứng nguyên tắc hoặc được sửa đổi theo quy trình dưới đây.
- Đề xuất sửa đổi PHẢI ghi lý do, điều khoản bị ảnh hưởng, bằng chứng, tác động
  đến công việc đang mở và cách chuyển đổi tài liệu hoặc giao thức liên quan.
  Thành viên còn lại PHẢI tham gia review. Người dùng PHẢI phê duyệt trước khi
  thông qua và merge. Ghi ngày sửa và quyết định phê duyệt trong lịch sử dự án.
- Dùng Semantic Versioning. Tăng **MAJOR** khi bỏ hoặc định nghĩa lại một
  nguyên tắc theo cách làm thay đổi nghĩa vụ hiện có. Tăng **MINOR** khi thêm
  nguyên tắc, thêm mục hoặc mở rộng quy định đáng kể. Tăng **PATCH** cho sửa lỗi
  hoặc làm rõ câu chữ mà giữ nguyên nghĩa vụ. Giữ ngày thông qua đầu tiên và
  cập nhật ngày sửa ở mỗi lần sửa đổi.

**Version**: 1.0.0 | **Ratified**: 2026-12-05 | **Last Amended**: 2026-12-05
