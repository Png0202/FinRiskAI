# Feature Specification: Chia tập dữ liệu Training, Validation và Testing khi khởi chạy huấn luyện

**Feature Branch**: `[002-training-dataset-splits]`

**Created**: 2026-12-05

**Status**: Clarified

**Input**: User description: "Ở Khởi chạy huấn luyện thêm vào chia tập dữ liệu Training Set, Validation Set, Testing Set"

## Clarifications

### Session 2026-12-05

- Q: Ở mục Khởi chạy huấn luyện, người dùng cấu hình phân chia Training Set, Validation Set và Testing Set theo cách nào? → A: Nhập trực tiếp tỷ lệ phần trăm (%) cho Training Set, Validation Set, Testing Set để hệ thống tự chia theo thứ tự thời gian.
- Q: Bạn có muốn hiển thị thêm thống kê xem trước số lượng mẫu và nhãn của từng tập ngay trước khi bấm Bắt đầu huấn luyện không? → A: Hiển thị cả khoảng thời gian lẫn thống kê xem trước (số mẫu cửa sổ, nhãn dương/âm, mẫu bị loại ở biên) khi dữ liệu sẵn có trên máy.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Xem rõ cấu trúc ba tập Training Set, Validation Set và Testing Set trước khi huấn luyện (Priority: P1)

Khi mở khu vực **Khởi chạy huấn luyện** của một bộ dữ liệu tài chính (cả bộ dữ liệu chuẩn quốc tế lẫn bộ dữ liệu doanh nghiệp tải lên), người nghiên cứu nhìn thấy tường minh phần **Chia tập dữ liệu** gồm ba tập tách biệt theo trình tự thời gian: **Training Set**, **Validation Set** và **Testing Set**, kèm phạm vi thời gian và mục đích sử dụng của từng tập (học tham số mô hình và chuẩn hóa trên Training Set; chọn trọng số tốt nhất và ngưỡng cảnh báo trên Validation Set; đánh giá độc lập một lần duy nhất trên Testing Set).

**Why this priority**: Hiện tại biểu mẫu huấn luyện chỉ hiển thị ba mốc ngày rời rạc khiến người dùng khó hình dung ranh giới bắt đầu – kết thúc của từng tập dữ liệu và quy tắc chống rò rỉ nhãn theo thời gian. Hiển thị tường minh ba tập là giá trị cốt lõi nhất của yêu cầu.

**Independent Test**: Mở trang chi tiết bất kỳ bộ dữ liệu nào, cuộn tới mục **Khởi chạy huấn luyện** và kiểm tra sự xuất hiện đầy đủ của ba khối **Training Set**, **Validation Set**, **Testing Set** với phạm vi thời gian hợp lệ và giải thích vai trò rõ ràng trước khi gửi yêu cầu huấn luyện.

**Acceptance Scenarios**:

1. **Given** người dùng mở trang chi tiết bộ dữ liệu chuẩn có sẵn mốc mặc định, **When** quan sát mục **Khởi chạy huấn luyện**, **Then** hệ thống hiển thị rõ ba tập **Training Set**, **Validation Set** và **Testing Set** theo đúng thứ tự thời gian cùng giai đoạn tương ứng của từng tập.
2. **Given** người dùng mở trang chi tiết bộ dữ liệu doanh nghiệp tải lên, **When** điền hoặc điều chỉnh cấu hình chia tập, **Then** phạm vi thời gian của **Training Set**, **Validation Set** và **Testing Set** cập nhật nhất quán mà không chồng lấn kỳ quan sát nhãn giữa các tập.

---

### User Story 2 - Thiết lập và điều chỉnh ranh giới chia ba tập dữ liệu an toàn theo thời gian (Priority: P2)

Người nghiên cứu có thể thiết lập hoặc điều chỉnh cách chia dữ liệu thành **Training Set**, **Validation Set** và **Testing Set** ngay trong biểu mẫu **Khởi chạy huấn luyện**, đồng thời được hệ thống kiểm tra tức thì để đảm bảo thứ tự thời gian hợp lệ và không vi phạm nguyên tắc chống rò rỉ dữ liệu tương lai.

**Why this priority**: Giúp người dùng chủ động thử nghiệm các kịch bản chia giai đoạn huấn luyện – kiểm định – kiểm tra khác nhau trên dữ liệu doanh nghiệp thực tế mà không nhập nhầm các mốc gây lỗi hoặc rò rỉ nhãn.

**Independent Test**: Thay đổi cấu hình chia ba tập trên biểu mẫu huấn luyện, kiểm tra phản hồi hợp lệ/lỗi ngay trên biểu mẫu và xác nhận tác vụ huấn luyện nhận đúng các mốc phân tập đã chọn.

**Acceptance Scenarios**:

1. **Given** người dùng điều chỉnh ranh giới giữa **Training Set**, **Validation Set** và **Testing Set** đúng thứ tự thời gian, **When** bấm **Bắt đầu huấn luyện**, **Then** hệ thống khởi tạo tác vụ huấn luyện với đúng ranh giới phân tập đã chọn và lưu lại cấu hình đó trong hồ sơ mô hình.
2. **Given** người dùng nhập mốc khiến thứ tự thời gian bị đảo ngược hoặc làm một trong ba tập rỗng / thiếu đủ hai lớp nhãn (khi dữ liệu có sẵn để kiểm tra), **When** gửi biểu mẫu huấn luyện, **Then** hệ thống từ chối khởi chạy và hiển thị thông báo chỉ rõ tập nào đang bị vi phạm.

---

### User Story 3 - Xem trước quy mô phân bổ dữ liệu của từng tập trước khi chạy huấn luyện (Priority: P3)

Trước khi tiêu tốn thời gian và tài nguyên tính toán để huấn luyện mô hình, người nghiên cứu có thể đối chiếu nhanh quy mô hoặc tỷ trọng của **Training Set**, **Validation Set** và **Testing Set** theo cấu hình cửa sổ quan sát đã chọn.

**Why this priority**: Giúp phát hiện sớm tình trạng tập kiểm định hoặc tập kiểm tra quá nhỏ, hoặc bị loại nhiều mẫu ở vùng biên kỳ nhãn, trước khi gửi tác vụ huấn luyện.

**Independent Test**: Thay đổi độ dài cửa sổ quan sát hoặc ranh giới chia tập trên một bộ dữ liệu sẵn có và đối chiếu thông tin tóm tắt của ba tập hiển thị ngay trong mục **Khởi chạy huấn luyện**.

**Acceptance Scenarios**:

1. **Given** một bộ dữ liệu có sẵn các quan sát để thống kê, **When** người dùng chọn cấu hình chia tập và số kỳ cửa sổ, **Then** người dùng thấy được thông tin phân bổ tương ứng của **Training Set**, **Validation Set** và **Testing Set** trước khi bấm chạy.

---

### Edge Cases

- Khi mốc bắt đầu **Validation Set** lớn hơn hoặc bằng mốc bắt đầu **Testing Set**, hoặc mốc bắt đầu **Testing Set** vượt quá ngày cuối đã quan sát nhãn: hệ thống chặn gửi biểu mẫu và thông báo rõ điều kiện thứ tự thời gian bắt buộc.
- Khi các quan sát nằm sát ranh giới phân tập có kỳ quan sát nhãn kéo dài sang tập kế tiếp (hoặc vượt quá ngày quan sát nhãn): hệ thống tự động loại các mẫu giao thoa đó khỏi tập trước để chống rò rỉ nhãn tương lai và thông tin rõ quy tắc này cho người dùng.
- Khi một trong ba tập (**Training Set**, **Validation Set** hoặc **Testing Set**) không có mẫu nào hoặc chỉ có một lớp nhãn duy nhất (toàn bộ âm hoặc toàn bộ dương): hệ thống báo rõ tên tập bị thiếu nhãn để người dùng điều chỉnh lại ranh giới chia tập.
- Khi bộ dữ liệu chuẩn được gắn trực tiếp trên hạ tầng đám mây và chưa có bản dữ liệu đầy đủ trên máy người dùng: khu vực chia tập vẫn hiển thị đầy đủ ba tập theo giai đoạn thời gian mà không báo lỗi thiếu tệp cục bộ.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Khu vực **Khởi chạy huấn luyện** PHẢI hiển thị mục **Chia tập dữ liệu** với đầy đủ ba tập được đặt tên rõ ràng gồm **Training Set**, **Validation Set** và **Testing Set**, nêu rõ vai trò của từng tập theo quy chuẩn đánh giá mô hình cảnh báo sớm kiệt quệ tài chính.
- **FR-002**: Hệ thống PHẢI cho phép người dùng nhập trực tiếp tỷ lệ phần trăm (`%`) dương cho **Training Set**, **Validation Set** và **Testing Set** (tổng đúng bằng `100%`), từ đó tự động xác định các mốc ngày ranh giới theo thứ tự thời gian sao cho tỷ trọng mẫu hợp lệ thực tế của ba tập bám sát nhất với tỷ lệ đã nhập.
- **FR-003**: Mọi cách chia **Training Set**, **Validation Set** và **Testing Set** PHẢI tuân thủ tuyệt đối thứ tự thời gian (không chia ngẫu nhiên trộn lẫn quá khứ – tương lai) và loại bỏ các mẫu có kỳ quan sát nhãn chưa kết thúc trước ranh giới tập kế tiếp hoặc vượt quá ngày cuối đã quan sát nhãn.
- **FR-004**: Hệ thống PHẢI kiểm tra tính hợp lệ của ba tập trước khi khởi chạy huấn luyện: ranh giới thời gian tăng dần nghiêm ngặt giữa **Training Set → Validation Set → Testing Set**, không vượt quá ngày cuối quan sát nhãn, và (khi dữ liệu có sẵn để kiểm tra trước) mỗi tập đều có đủ cả hai nhãn sự kiện (`0` và `1`).
- **FR-005**: Khu vực chia tập dữ liệu PHẢI hiển thị trực tiếp cho từng tập (**Training Set**, **Validation Set**, **Testing Set**) phạm vi thời gian bắt đầu – kết thúc và vai trò sử dụng; đồng thời khi dữ liệu có sẵn trên máy, PHẢI hiển thị xem trước số lượng mẫu cửa sổ hợp lệ, tỷ trọng thực tế, phân bố nhãn dương/âm của từng tập và tổng số mẫu bị loại ở vùng biên kỳ nhãn (cập nhật động khi người dùng đổi tỷ lệ chia tập, độ dài cửa sổ hoặc kỳ dự báo).
- **FR-006**: Các ranh giới phân chia **Training Set**, **Validation Set** và **Testing Set** đã dùng khi khởi chạy huấn luyện PHẢI được ghi nhận nhất quán vào hồ sơ cấu hình của mô hình sau khi hoàn tất để đảm bảo khả năng tái lập thực nghiệm.

### Key Entities *(include if feature involves data)*

- **Cấu hình chia tập dữ liệu (Dataset Split Configuration)**: Đại diện cho quy tắc phân tách chuỗi quan sát doanh nghiệp thành ba giai đoạn nối tiếp theo thời gian (mốc bắt đầu Validation Set, mốc bắt đầu Testing Set, và ngày cuối đã quan sát đủ nhãn).
- **Tập phân tách (Data Split — Training Set / Validation Set / Testing Set)**: Mỗi tập gồm phạm vi thời gian hiệu lực, mục đích sử dụng trong quy trình học máy (huấn luyện & chuẩn hóa / tinh chỉnh & chọn ngưỡng / đánh giá cuối cùng đã khóa), và thống kê mẫu hợp lệ sau khi lọc chồng lấn kỳ nhãn.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% trang chi tiết bộ dữ liệu có biểu mẫu **Khởi chạy huấn luyện** hiển thị tường minh cả ba tập **Training Set**, **Validation Set** và **Testing Set** cùng phạm vi thời gian và vai trò tương ứng.
- **SC-002**: Người dùng có thể thiết lập hoặc điều chỉnh cấu hình chia ba tập dữ liệu và khởi chạy huấn luyện trong dưới 30 giây mà không cần tự nhẩm tính ranh giới bắt đầu – kết thúc của từng tập.
- **SC-003**: 100% cấu hình chia tập sai thứ tự thời gian hoặc làm thiếu lớp nhãn trên bộ dữ liệu sẵn có đều bị phát hiện và thông báo rõ tên tập gặp vấn đề ngay trước khi tiến trình huấn luyện được tạo.
- **SC-004**: 0% mẫu dữ liệu trong **Training Set** và **Validation Set** có ngày kết thúc kỳ quan sát nhãn vượt qua mốc bắt đầu của tập kế tiếp (đảm bảo không rò rỉ nhãn tương lai).

## Assumptions

- Quy tắc chia tập của dự án tuân theo Hiến chương FinRiskAI (Constitution v1.0.0, Mục III — Chống rò rỉ dữ liệu): bắt buộc phân tập theo thứ tự thời gian, mọi tham số điền khuyết và chuẩn hóa chỉ học trên **Training Set**, ngưỡng phân loại chọn trên **Validation Set**, và **Testing Set** chỉ dùng để đánh giá khóa cuối cùng.
- Với bộ dữ liệu chuẩn V4FinBench, các mốc thời gian mặc định hiện hành của dự án vẫn được giữ làm cấu hình khởi đầu để đảm bảo tính đối sánh nhất quán giữa các lần chạy nghiên cứu, trừ khi người dùng chủ động thay đổi trên biểu mẫu.
