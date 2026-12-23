# Tiến độ FinRisk AI

## Tuần 1 · Khảo sát và thiết lập môi trường

Đã lập [kế hoạch 15 tuần](PROJECT_PLAN.md), khảo sát máy, lập [hồ sơ môi trường](ENVIRONMENT.md) và tích hợp dashboard demo dùng dữ liệu giả lập. Đã chuyển luồng train LSTM sang PyTorch để thử với chuỗi chỉ tiêu tài chính giả lập.

| Hạng mục | Phụ trách dự kiến | Trạng thái |
| --- | --- | --- |
| Khảo sát CPU, RAM, GPU, driver, CUDA, ổ đĩa, Windows | A và B | Hoàn tất khảo sát. Kiểm tra CUDA trong PyTorch chờ cài thư viện. |
| Kiểm tra Python và Git, chọn nguồn chính thức | B | Đã được xác nhận cài đặt. Tải từ Python.org và GitHub bị chặn ở cổng 443 với lỗi curl (7) Bad access. |
| Tạo `.gitignore` cho Python, React và AI/ML | B | Đã tạo. Kiểm tra bằng Git chờ công cụ. |
| Tạo môi trường Python, cài PyTorch CPU và các thư viện | B | Dashboard dùng `.venv`. Huấn luyện dùng `.venv-train` với Python 3.12 và bộ phụ thuộc riêng. |
| Kiểm tra import, CPU/CUDA, phép tính Tensor và tạo `requirements.txt` | B | Đã kiểm tra nạp PyTorch CPU 2.8.0 và tính tensor. Dùng `requirements-training.txt` để cài các gói huấn luyện. |
| Khởi tạo và kiểm tra repo Git | B | Chưa thực hiện, phụ thuộc Git hoạt động và quyền ghi `.git`. |
| Chốt nguồn dữ liệu, nhãn sự kiện và thời hạn dự báo | A | Hoàn tất chốt Tuần 1: tập **V4FinBench**, bài toán **Financial Distress Early Warning**, dự báo **1 năm tới** (`company_years_h2.parquet`), chỉ số chính **PR-AUC, Recall, F1-Score**, mô hình đề xuất **VMD + Fuzzy + Transformer + XAI**. |
| Chốt đầu vào và đầu ra cho API cảnh báo | B | Chưa bắt đầu. |
| Tích hợp dashboard demo và API tra cứu | B | Đã có bản tra cứu doanh nghiệp, ngày, xu hướng và các yếu tố tính điểm trên dữ liệu giả lập. |
| Chuyển luồng huấn luyện LSTM | A và B | Đã chạy 20 epoch trên dữ liệu giả lập, kiểm tra đường đọc CSV và nạp lại trọng số. Hướng dẫn nằm trong [README](README.md#huấn-luyện-lstm). |

Sau mỗi tuần, cập nhật kết quả kiểm chứng, vướng mắc, người phụ trách và việc tiếp theo.

## Tái cấu trúc repository · 04/12/2026

Đã tổ chức thư mục theo mục 9 của kế hoạch Word, tách dashboard thành `backend/` và `frontend/`, mã tạo chuỗi sang `preprocessing/`, LSTM sang `models/baselines/` và đánh giá sang `evaluation/`. [README](README.md#cây-thư-mục) ghi vị trí các nhánh nghiên cứu, dữ liệu, tài liệu và báo cáo.

Trên bản sao chỉ gồm các tệp nguồn và tài liệu thuộc phạm vi Git, dùng hai môi trường Python hiện có: 7/7 test đạt, cả đường import mới và cũ tải được cùng ứng dụng/mô hình. Luồng demo LSTM chạy 1 epoch trên CPU và tạo đủ checkpoint, cấu hình, lịch sử và metrics trong thư mục thử tạm. Dashboard đang chạy trả HTTP 200 cho trang chính, CSS, health và một truy vấn dự báo.

## Hoàn thiện Studio, Kaggle Cloud và tích hợp V4FinBench · 05/12/2026

Đã tích hợp blueprint `studio` (`backend/studio.py`, `backend/cloud.py`, `backend/training_worker.py`) vào `backend/app.py`, lược bỏ các trang mô phỏng dữ liệu giả lập và trang trống, chỉ giữ 3 khu vực chính: `/datasets`, `/kaggle`, `/models`. Cập nhật trang `/kaggle` hiển thị tên tài khoản đang kết nối cùng phương thức xác thực từ Kaggle CLI và chuyển thông báo sang dạng thông báo nổi (`frontend/static/toast.js`) tự ẩn sau 4 giây.

Cập nhật định hướng chốt Tuần 1: tải từ điển 131 biến `data/metadata/column_descriptions.md`, xây dựng `preprocessing/v4finbench.py` nạp Parquet `V4FinBench` (mặc định `h2` = dự báo 1 năm tới), chuẩn hóa/winsorize chống rò rỉ trên tập train và gắn trực tiếp `sebastiantomczak10/v4-group-corporate-bankruptcy` qua `dataset_sources` khi đẩy kernel lên Kaggle Cloud. Bổ sung thanh tiến trình, danh sách bước thực thi, cửa sổ trạng thái trực tiếp và cơ chế tự động đồng bộ chuyển thẳng sang trang Chi tiết mô hình tại `/jobs/<id>`.

## Bổ sung trang nghiên cứu V4FinBench · 05/12/2026

Trang chi tiết bộ dữ liệu và [kiểm toán dữ liệu](data_audit.md) trình bày quy mô benchmark, kết quả kiểm toán h2 và 14 cấu hình đề xuất. Công cụ trên Studio tính sáu chỉ số tại một ngưỡng từ TP, FP, FN, TN. Bộ unittest đạt 10/10. Kiểm thử Node đạt với ví dụ, mẫu số 0 và số đếm sai. Chrome đã tải trang, tính lại sau khi đổi TP và báo lỗi khi xóa đầu vào. [Task Spec Kit](specs/001-v4finbench-research/tasks.md)

Công cụ Evaluation Metrics đã chuyển sang dùng kết quả test và validation từ các lần chạy V4FinBench. Đã kiểm tra lọc nguồn dữ liệu, ma trận thiếu hoặc sai và các phép tính. Bộ unittest đạt 11/11 và kiểm thử công thức Node đạt.

## Bổ sung chia tập Training, Validation và Testing theo tỷ lệ thời gian · 05/12/2026

Mục **Khởi chạy huấn luyện** tại `/datasets/<key>` đã bổ sung cấu hình tỷ lệ phần trăm trực tiếp cho **Training Set**, **Validation Set** và **Testing Set** (tổng `100%`), tự động quy đổi sang các mốc ngày cắt theo thứ tự thời gian chống rò rỉ kỳ nhãn (không chia ngẫu nhiên, không nhìn nhãn khi chọn mốc cắt), kèm thanh tỷ trọng và ba thẻ xem trước phạm vi thời gian, số mẫu cửa sổ, phân bố nhãn dương/âm và số mẫu bị loại ở vùng biên khi dữ liệu có sẵn trên máy (`frontend/static/dataset-splits.js`, `backend/dataset_profile.py`, `evaluation/temporal.py`). Bổ sung `--split-ratios` vào `scripts/train_lstm.py` để đồng bộ cả luồng CPU cục bộ lẫn Kaggle Cloud và lưu `split_ratios` cùng các mốc ngày vào `config.json`, đồng thời giữ tương thích ngược với bộ tham số mốc ngày hiện hữu. Bộ kiểm thử Python `unittest` đạt 22/22, kiểm thử Node đạt 2/2, và chạy kiểm chứng 1 epoch trên `.venv-train` tạo đủ `config.json` với `split_ratios` và mốc chia thời gian chính xác. [Task Spec Kit](specs/002-training-dataset-splits/tasks.md)

## Đồ thị tri thức repository · 22/12/2026

Đã lập đồ thị từ 138 tệp trong cây làm việc tại HEAD `219d94b`, gồm 682 nút, 1.742 quan hệ và 31 cụm. Đã đối chiếu nguồn và đầu mút của các quan hệ, kiểm tra HTML ngoại tuyến trên Chrome và xác nhận tìm kiếm nút, xem chi tiết và bật/tắt cạnh. `python -m unittest discover -s tests -v` trong `.venv` đạt 22/22. `node --test tests/test_confusion_metrics.cjs tests/test_dataset_splits.cjs` đạt 2/2. Lần kiểm tra này chưa chạy huấn luyện V4FinBench. [Báo cáo đồ thị](graphify-out/GRAPH_REPORT.md) · [Đồ thị tương tác](graphify-out/graph.html)


## Tích hợp thực nghiệm mất cân bằng lớp E1–E4 và nâng cấp Studio · 22/12/2026

- **Weighted BCE & Review chéo:** Bổ sung `TrainingConfig.weighted_bce` (mặc định tắt), `compute_pos_weight` và `build_loss_fn` trong `models/baselines/training.py` (tính `pos_weight = N_negative / N_positive` trực tiếp từ tập Train thực sau undersampling, truyền logits trực tiếp vào `BCEWithLogitsLoss`) cùng bộ kiểm thử `tests/test_weighted_bce.py`. Hoàn tất review chéo độc lập các thay đổi undersampling và `scripts/train_lstm.py` của Codex/Skydive qua AgentBridge.
- **Tích hợp website Studio (`/datasets/<key>`, `/jobs/<key>`, `/models`, `/models/<key>`):**
  - Thêm bộ chọn **E1–E4**, tỷ lệ undersampling **1/3/5/10** (mặc định `5`) và **biểu đồ thanh trực quan Trước → Sau** phân bố lớp tập Train (quy mô cửa sổ & tỷ lệ cân bằng lớp 0–100%, cập nhật thời gian thực, ghi rõ khi tính từ cửa sổ thực tế vs ước tính trước khi giới hạn doanh nghiệp, ẩn hoàn toàn ở chế độ cloud-only).
  - Bổ sung `preprocessing/undersampling.py` vào `SOURCES` của `backend/cloud.py` cho kernel Kaggle.
  - Bổ sung bảng **So sánh thực nghiệm (từ artifacts thực)** trên `/models` (PR-AUC, ROC-AUC đọc trực tiếp từ `metrics.json` hoặc `—` khi thiếu, Precision, Recall, F1-Score, Brier, Confusion Matrix Test, lọc theo E1–E4 và cảnh báo/lọc nhóm tương đương về nguồn/horizon, đặc trưng, cửa sổ và mốc chia thời gian), cùng bảng và biểu đồ Train trước/sau + Confusion Matrix trên `/models/<key>`.
  - Sửa lỗi preflight/tiến độ và thông báo: `backend/training_worker.py` kiểm tra preflight `.venv-train` (PyTorch cho CSV; `pandas`/`pyarrow` cho V4FinBench Parquet cục bộ); `job_progress_snapshot` chỉ đánh dấu hoàn thành các bước thực sự đã chạy (lỗi preflight trả `0%`, không tô xanh giả); `POST /train/<key>` xóa flash cũ tồn đọng trước khi gắn thông báo khởi tạo tác vụ mới.
- **Kiểm chứng:**
  - `.venv`: `unittest tests.test_studio_experiments tests.test_studio_kaggle` đạt **22/22**; `test_temporal_splits` + `test_training_sequences` đạt **8/8** (tổng **30/30**).
  - `.venv-train`: `unittest tests.test_weighted_bce tests.test_undersampling_skydive` đạt **11/11**.
  - Frontend Node: `node --test tests/test_dataset_splits.cjs tests/test_confusion_metrics.cjs` đạt **3/3**.
  - Kiểm thử end-to-end luồng CSV cục bộ E4 (tỷ lệ 3:1, 2 epoch) trong `TemporaryDirectory` bằng **dữ liệu tổng hợp chỉ để kiểm thử luồng** đạt `status=complete`, `100%` (5/5 bước `done`), `pos_weight=3.0`, đủ `metrics.json` và Confusion Matrix; thư mục tạm tự xóa, không tạo artifact giả trong `artifacts/`.
- **Cập nhật runtime & ROC-AUC (22/12/2026):**
  - Bổ sung ghi `roc_auc` thực vào `metrics.json` trong `evaluation/classification.py` (trả `None` / JSON `null` khi chỉ có 1 lớp, không bịa số), kèm `tests/test_classification_metrics.py`.
  - Siết chặt `comparison_signature` trong `backend/studio.py` bao gồm `max_companies`, danh tính dataset/horizon và quy mô/phân bố lớp tập test, cảnh báo rõ khi thiếu metadata xác minh.
  - Sau khi người dùng chấp thuận cài `pandas==3.1.2` và `pyarrow==27.0.0` (wheel binary-only từ PyPI) vào `.venv-train`, đã xác minh `import torch, pandas, pyarrow` (`torch=2.8.0+cpu`, tính tensor bình thường), đọc thành công tệp Parquet thực `data/raw/v4finbench/company_years_h2.parquet` (`123` đặc trưng, mẫu kiểm tra `20` DN = `128` quan sát: `1` dương, `127` âm) và `trainer_python(needs_parquet=True)` trả về `.venv-train\Scripts\python.exe`.
  - **Sửa lỗi Windows UTF-8 cho worker cục bộ:** Bổ sung `worker_subprocess_env()` (`PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8` chỉ cho tiến trình con, không đổi encoding hệ thống) để khắc phục lỗi `charmap` khi ghi log tiếng Việt; kiểm thử hồi quy `tests.test_studio_experiments` đạt **13/13**.
- **Chạy kiểm tra quy trình thực tế giới hạn trên `V4FinBench (h2)` cục bộ CPU (22/12/2026):**
  - **E4 (`job f3585e414d8c4bd48037df285bb49775` — thành công):** `max_companies=10.000`, `window=3`, split `60/20/20`, `1 epoch`, `seed=42`, tỷ lệ `5:1`. Phân bố Train: `41` dương / `16.045` âm → `41` dương / `205` âm, `pos_weight=5`; ngưỡng validation `0.5302`; tập test: `PR-AUC=0.037`, `ROC-AUC=0.825`, `Precision=0`, `Recall=0`, `F1=0`, Confusion Matrix `TP=0, FP=0, FN=21, TN=7.625`. **Lưu ý:** đây chỉ là lần chạy kiểm tra quy trình ở cấu hình giới hạn (1 epoch, 10.000 DN), **không dùng để kết luận nghiên cứu**.
  - **E1 (`job 6254557210074fb3893ba7f93bd3ddc8` — thành công 100%, cùng split/windows với E4):** ngưỡng validation `0.0105`; tập test (`7.646` mẫu): `PR-AUC=0.042`, `ROC-AUC=0.897`, `Precision=0.031`, `Recall=0.667`, `F1=0.059`, Confusion Matrix `TP=14, FP=443, FN=7, TN=7.182`. **Lưu ý:** kiểm tra quy trình giới hạn (1 epoch, 10.000 DN), **không dùng để kết luận nghiên cứu**.
  - **E2 (`job 3717f524b8624f13944c680982d47075` — thành công 100%, cùng split/windows với E1/E4):** Train `41/16.045 → 41/205` (tỷ lệ `5:1`); tập test (`7.646` mẫu): `PR-AUC=0.039`, `ROC-AUC=0.800`, `Precision=0.500`, `Recall=0.048`, `F1=0.087`, Confusion Matrix `TP=1, FP=1, FN=20, TN=7.624`. **Lưu ý:** chỉ là chạy kiểm tra vận hành giới hạn (1 epoch, 10.000 DN), **không dùng để kết luận nghiên cứu**.
  - **E3 (`job 97313e738deb4967b176cbc95f0fccc1` — thành công 100%, cùng nhóm `max_companies=10.000` / `test=7.646` với E1/E2/E4):** `max_companies=10000` ghi trực tiếp trong `config.json`; Train giữ nguyên `41` dương / `16.045` âm (`16.086` cửa sổ), `pos_weight=391.341`; ngưỡng validation `0.6421`; tập test (`7.646` mẫu): `PR-AUC=0.096`, `ROC-AUC=0.914`, `Precision=0.040`, `Recall=0.048`, `F1=0.043`, `Brier=0.061`, Confusion Matrix `TP=1, FP=24, FN=20, TN=7.601`. **Lưu ý:** 1 epoch chỉ dùng kiểm thử vận hành end-to-end, **không dùng để kết luận nghiên cứu**.
  - **Sửa lỗi dedup `nonce` & đồng bộ form sau nút Back trình duyệt:** `POST /train/<key>` chỉ dedup khi job cũ đang chạy và trùng `(provider, args)`, còn job đã kết thúc hoặc đổi cấu hình sẽ cấp `job_id` mới (`uuid4().hex`); `frontend/static/dataset-splits.js` bổ sung `attachSplitPreview` và `attachProviderToggle` tự đồng bộ preview/biểu đồ Train và khối Kaggle/`required` trên `pageshow`/`load` (không xóa lựa chọn người dùng, không tự tick đồng ý; `node --test` đạt **5/5**).
  - **Sửa lưu & xác minh `max_companies`:** `scripts/train_lstm.py` ghi `max_companies` vào `config.json` cho mọi lần chạy V4FinBench mới; `backend/studio.py` lưu `max_companies` vào `job.json` và với artifact cũ chỉ đối chiếu từ `job.json` liên kết (`id` và `model` khớp), không suy đoán cho artifact không có job liên kết (vẫn giữ cảnh báo thiếu metadata).
- **Giới hạn mở (chưa hoàn tất thực nghiệm nghiên cứu):**
  - Đã hoàn tất 4 lần chạy kiểm thử vận hành 1 epoch / 10.000 DN (E1–E4), nhưng **chưa chạy bộ thực nghiệm nghiên cứu đầy đủ** (đủ epoch hội tụ / toàn bộ `V4FinBench h2`) để rút ra kết luận khoa học. `artifacts/imbalance_smoke` và test E2E CSV trong thư mục tạm là dữ liệu tổng hợp, không phải kết quả thực và bị loại khỏi Studio.
