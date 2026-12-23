# Đồ thị tri thức FinRiskAI

Ảnh chụp cây làm việc ngày **22/12/2026**, trên nhánh `setup/spec-kit` tại HEAD `219d94b`. Đồ thị bao phủ **138 đường dẫn repository**, gồm cả tệp chưa commit và các thư mục dự kiến được đánh dấu bằng `.gitkeep`. Phân tích ngữ nghĩa đã đọc đủ **38 tài liệu Markdown có nội dung**. Đồ thị có hướng gồm **682 nút, 1.742 quan hệ và 31 cụm**, gồm 1.674 quan hệ trích xuất trực tiếp và 68 quan hệ suy luận. Quan hệ khác loại giữa cùng hai nút được giữ riêng, còn những dòng cùng chứng minh một quan hệ được lưu trong `also_seen`.

[Mở đồ thị tương tác](graph.html) · [Dữ liệu đồ thị](graph.json)

## Các luồng chính

| Luồng | Kết nối trong repository |
| --- | --- |
| Studio | Flask đăng ký blueprint Studio. Các tuyến dữ liệu, Kaggle và kho mô hình kết nối hàm xử lý với template Jinja và tài nguyên JavaScript. [Flask](../backend/app.py) · [Studio](../backend/studio.py) · [Giao diện](../frontend/templates/studio/dataset.html) |
| Dữ liệu và chia tập | Studio tạo hồ sơ CSV/Parquet và đưa thống kê vào trang bộ dữ liệu để xem trước tỷ lệ. Backend kiểm tra cấu hình và CLI tính lại mốc theo dữ liệu huấn luyện. Quy tắc thời gian bỏ các cửa sổ có nhãn chưa quan sát được hoặc vượt ranh giới tập chia. [Hồ sơ](../backend/dataset_profile.py) · [Xem trước](../frontend/static/dataset-splits.js) · [Quy tắc chia](../evaluation/temporal.py) · [Hợp đồng 002](../specs/002-training-dataset-splits/contracts/training-splits.md) |
| Huấn luyện | Worker chạy `scripts.train_lstm` cục bộ hoặc đóng gói cùng điểm vào đó vào kernel Kaggle. Với h2, V4FinBench dùng `company_years_h2.parquet` để dự báo trước một năm. RiskLSTM là baseline đã triển khai. VMD + Fuzzy + Transformer + XAI là kiến trúc đề xuất. [Worker](../backend/training_worker.py) · [Đóng gói](../backend/cloud.py) · [CLI](../scripts/train_lstm.py) · [Quyết định](../DECISIONS.md) |
| Đánh giá | Mô hình khớp tiền xử lý trên train, chọn checkpoint theo validation loss và ngưỡng theo F1 của validation, sau đó áp dụng ngưỡng cho test. Studio đọc ma trận nhầm lẫn trong các run h2 đã lưu để tính chỉ số. [Huấn luyện](../models/baselines/training.py) · [Đánh giá](../scripts/train_lstm.py) · [Ma trận nhầm lẫn](../frontend/templates/studio/v4_research.html) |
| Quản trị | Hiến chương, hai bộ đặc tả và các kỹ năng Spec Kit nối quy tắc nghiên cứu với hợp đồng triển khai, nhiệm vụ và kiểm thử. [Hiến chương](../.specify/memory/constitution.md) · [Đặc tả 001](../specs/001-v4finbench-research/spec.md) · [Đặc tả 002](../specs/002-training-dataset-splits/spec.md) |

## Điểm nối giữa các cụm

- `SplitBucket` nối phần đo CSV/Parquet của Studio, quy tắc chia theo thời gian và bài kiểm thử đối chiếu các bucket với cửa sổ dùng để huấn luyện. [Hồ sơ dữ liệu](../backend/dataset_profile.py) · [Quy tắc thời gian](../evaluation/temporal.py) · [Kiểm thử](../tests/test_temporal_splits.py)
- `config.json` và `metrics.json` nối worker, đồng bộ artifact, kho mô hình và công cụ chỉ số trên trang nghiên cứu. [Kaggle](../backend/cloud.py) · [Studio](../backend/studio.py) · [Báo cáo h2](../data_audit.md)
- Các đường dẫn cũ ở `api/` và `src/finrisk/` chuyển tiếp sang mã triển khai hiện hành. [API tương thích](../api/app.py) · [Import RiskLSTM tương thích](../src/finrisk/models/lstm.py)

## Phạm vi và cách đọc

- Phạm vi lấy theo Git và gồm các tệp làm việc chưa commit. `.git`, môi trường ảo, dữ liệu cục bộ, checkpoint và thư mục bị Git bỏ qua nằm ngoài phạm vi. Nhật ký bàn giao `.agents/messages.jsonl` được loại khỏi việc đọc nội dung. Đồ thị phản ánh ảnh chụp trước khi ghi mục kết quả này vào `PROGRESS.md`.
- AST được dùng cho mã. Với Jinja, tuyến Flask, liên kết Markdown và tệp phụ thuộc, quan hệ đến từ tham chiếu trực tiếp trong nguồn. Giao diện đánh dấu `EXTRACTED` và `INFERRED`. Các nhánh thực thi động vẫn cần đối chiếu với mã.
- Ba lượt trích xuất ngữ nghĩa dùng tác nhân trong phiên. Công cụ điều phối không trả số token thực tế. Lần phân tích này kiểm tra repository và đồ thị, chưa chạy huấn luyện trên V4FinBench.
- `graphify-out/` xuất hiện trong `git status` dưới dạng tệp mới. HTML chạy độc lập để tìm nút, lọc theo cụm và xem nguồn của quan hệ.



---

# Graph Report - FinRiskAI  (2026-12-22)

## Corpus Check
- 138 files · ~66,913 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 682 nodes · 1742 edges · 31 communities (27 shown, 4 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 68 edges (avg confidence: 0.86)
- Token cost: unavailable from the semantic subagent runtime

## Graph Freshness
- Built from commit: `219d94b`
- This graph also includes uncommitted working-tree contents.
- A full rebuild refreshes semantic links, route bindings and repository inventory after changes.

## Community Hubs (Navigation)
- Chuỗi tài chính, chia thời gian và huấn luyện
- Đặc tả 002 và giao diện chọn tỷ lệ
- Kỹ năng và mẫu tài liệu Spec Kit
- RiskLSTM, phụ thuộc và tương thích import
- Hồ sơ CSV/Parquet và thống kê tập chia
- Kaggle Cloud, worker và kiểm thử Studio
- Bối cảnh, quyết định và tiến độ dự án
- Tiện ích PowerShell của Spec Kit
- Benchmark V4FinBench h2 và đặc tả 001
- Khởi động Flask, API tương thích và health
- Theo dõi và đồng bộ tác vụ huấn luyện
- Template và tài nguyên giao diện Studio
- Chống rò rỉ thời gian và thiết kế đối sánh
- Gửi tác vụ từ Studio
- Hiến chương và nguồn gốc dữ liệu
- Xử lý các mục Markdown trong Spec Kit
- Danh mục, tải CSV và trang chi tiết dữ liệu
- Chọn ngưỡng, tập test khóa và kết quả run
- Các bước thực thi workflow Spec Kit
- Chỉ số nghiên cứu và bằng chứng đánh giá
- Từ điển đặc trưng tài chính
- Kiểm tra môi trường huấn luyện
- Danh mục đặc trưng và tìm Parquet
- Tích hợp và điều kiện chạy workflow
- Đầu vào duyệt đặc tả và kế hoạch
- Khai báo workflow
- Lưu trữ dữ liệu và artifact
- Cấu hình xác nhận tích hợp
- Đầu vào đặc tả của workflow

## God Nodes (most connected - your core abstractions)
1. `Observation` - 27 edges
2. `train()` - 22 edges
3. `run()` - 22 edges
4. `RiskLSTM · implemented PyTorch baseline` - 19 edges
5. `SplitBucket` - 18 edges
6. `Kaggle Cloud private kernel training` - 17 edges
7. `build_windows()` - 16 edges
8. `StudioKaggleTest` - 16 edges
9. `V4FinBench h2 · one-year forecast` - 16 edges
10. `Chronological training, validation and testing split` - 16 edges

## Surprising Connections (you probably didn't know these)
- `run()` --submits_job_to--> `Kaggle Cloud private kernel training`  [EXTRACTED]
  backend/training_worker.py → README.md
- `resolve_temporal_split_by_ratios()` --implements--> `Chronological training, validation and testing split`  [EXTRACTED]
  evaluation/temporal.py → README.md
- `RiskLSTM` --implements--> `RiskLSTM · implemented PyTorch baseline`  [EXTRACTED]
  models/baselines/lstm.py → DECISIONS.md
- `train_model()` --fits--> `Train-only scaling and winsorization`  [EXTRACTED]
  models/baselines/training.py → PROGRESS.md
- `run()` --evaluates--> `Locked test evaluation after model and threshold freeze`  [EXTRACTED]
  scripts/train_lstm.py → AGENTS.md

## Import Cycles
- None detected.

## Communities (31 total, 4 thin omitted)

### Community 0 - "Chuỗi tài chính, chia thời gian và huấn luyện"
Cohesion: 0.05
Nodes (34): clean_financial_csv(), export_zscores(), classification_metrics(), select_threshold(), _resolve_grouped_entries(), resolve_split_from_buckets(), resolve_temporal_split_by_ratios(), split_windows() (+26 more)

### Community 1 - "Đặc tả 002 và giao diện chọn tỷ lệ"
Cohesion: 0.06
Nodes (48): Require both label classes per split when preflight data is available, Estimated split years before cloud-only data is resolved, Private Kaggle kernel with an uploaded CSV, Uploaded CSV initial 70/15/15 split, Removal of the fixed 2 MiB CSV upload ceiling, Feature 002 specification marked Clarified, Feature 002 plan records both Constitution checks as passing, Feature 002 specification quality checklist records 16/16 (+40 more)

### Community 2 - "Kỹ năng và mẫu tài liệu Spec Kit"
Cohesion: 0.09
Nodes (37): Append-only convergence task phase, Implementation checklist gate, Constitution Check before research and after design, Semantic versioning of the constitution, Feature interface contracts, Feature data model (data-model.md), Spec Kit extension hook configuration, Feature-directory pointer (+29 more)

### Community 3 - "RiskLSTM, phụ thuộc và tương thích import"
Cohesion: 0.04
Nodes (3): Documented Windows CPU PyTorch 2.8.0 pin, Local Python 3.12/3.13 x64 CPU training environment, RiskLSTM

### Community 4 - "Hồ sơ CSV/Parquet và thống kê tập chia"
Cohesion: 0.09
Nodes (16): _csv_buckets(), csv_split_buckets(), _measure(), _parquet_buckets(), parquet_profile(), parquet_split_buckets(), serialize_buckets(), SplitBucket (+8 more)

### Community 5 - "Kaggle Cloud, worker và kiểm thử Studio"
Cohesion: 0.16
Nodes (10): import_outputs(), kaggle(), kaggle_account(), remote_logs(), remote_status(), write_kernel(), sync_job_state(), append_log() (+2 more)

### Community 6 - "Bối cảnh, quyết định và tiến độ dự án"
Cohesion: 0.12
Nodes (18): Antigravity cross-review via AgentBridge, Synchronized repository records and feature artifacts, Separate local Flask dashboard environment, Versioned alert explanations and stability checks, Codex and Antigravity cross-review with user merge approval, FastAPI and React · planned deployment direction, GitHub Spec Kit requirements and planning workflow, Studio · Flask and Jinja dashboard (+10 more)

### Community 7 - "Tiện ích PowerShell của Spec Kit"
Cohesion: 0.16
Nodes (23): ConvertTo-AsciiJson(), Find-SpecifyRoot(), Format-SpecKitCommand(), Get-CurrentBranch(), Get-FeaturePathsEnv(), Get-InvokeSeparator(), Get-NormalizedPriority(), Get-Python3Command() (+15 more)

### Community 8 - "Benchmark V4FinBench h2 và đặc tả 001"
Cohesion: 0.11
Nodes (21): Comparison plan for eight baselines, five hybrids and the proposed model, Benchmark and audited h2 scope, source and license, Kaggle dataset_sources mounted benchmark input, Feature 001 task checklist marked complete, Distress criteria · solvency, profitability and liquidity, Financial Distress Early Warning, Audited h2 2020 · no positive labels, Audited h2 · 996,500 rows, 187,805 firms, 3,054 positives (+13 more)

### Community 9 - "Khởi động Flask, API tương thích và health"
Cohesion: 0.12
Nodes (6): health(), index(), Legacy import paths forwarding to functional modules, GET /, GET /health, AppRoutingTest

### Community 10 - "Theo dõi và đồng bộ tác vụ huấn luyện"
Cohesion: 0.17
Nodes (17): artifacts(), combined_job_log(), job_detail(), job_folder(), job_progress_snapshot(), jobs(), model_dir(), models() (+9 more)

### Community 11 - "Template và tài nguyên giao diện Studio"
Cohesion: 0.16
Nodes (5): connection(), model_detail(), GET/POST /kaggle, GET /datasets, GET /models/<key>

### Community 12 - "Chống rò rỉ thời gian và thiết kế đối sánh"
Cohesion: 0.15
Nodes (20): h2 window audit · 3 and 6 periods retain both classes, Company-specific windows ending at forecast time (including VMD), Audited windows break at missing years, Preserved CSV originals, row cleaning and duplicate key validation, CSV schema · company, as-of date, label and label end date, Point-in-time feature availability, Fuzzy membership functions and rules · planned, Exclude immature and split-boundary labels (+12 more)

### Community 13 - "Gửi tác vụ từ Studio"
Cohesion: 0.16
Nodes (9): kaggle_cli(), csrf_context(), login(), number(), ratio_value(), train(), train_python(), verify_form() (+1 more)

### Community 14 - "Hiến chương và nguồn gốc dữ liệu"
Cohesion: 0.13
Nodes (10): Ablation comparisons on a common protocol, Dataset provenance, raw preservation and schema checks, Dataset source, version, licensing and dictionary, Corporate financial distress early warning, Research hypothesis, comparison protocol and evidence, Financial label and ratio correctness, V4FinBench released main_label, FinRiskAI Constitution v1.0.0 (+2 more)

### Community 15 - "Xử lý các mục Markdown trong Spec Kit"
Cohesion: 0.16
Nodes (9): _anchor(), protect_code(), _link_labels(), _main(), replace_section(), SectionCandidate, SectionDiagnostic, SectionReplacementError (+1 more)

### Community 16 - "Danh mục, tải CSV và trang chi tiết dữ liệu"
Cohesion: 0.19
Nodes (13): dataset(), dataset_detail(), dataset_root(), dataset_split_profiles(), datasets(), download_csv(), recorded_v4_metrics(), upload() (+5 more)

### Community 17 - "Chọn ngưỡng, tập test khóa và kết quả run"
Cohesion: 0.26
Nodes (13): BiLSTM → LSTM with dropout and early stopping, Run-backed confusion-matrix metrics in Studio, Primary evaluation · PR-AUC (Average Precision), recall and F1, Recorded h2 RiskLSTM test run · AP 0.05746, recall 26.16%, F1 12.91%, Training job progress, logs and model sync, Locked test evaluation after model and threshold freeze, Verified real-data evidence and reproducible assessment, RiskLSTM · implemented PyTorch baseline (+5 more)

### Community 19 - "Các bước thực thi workflow Spec Kit"
Cohesion: 0.18
Nodes (11): args, steps, command, id, input, integration, message, on_reject (+3 more)

### Community 20 - "Chỉ số nghiên cứu và bằng chứng đánh giá"
Cohesion: 0.28
Nodes (9): Brier score and additional evaluation diagnostics, Six metrics derived from stored confusion-matrix counts, V4FinBench run and validation/test result selector, Empty state when run evidence is missing, Verified real data for research acceptance, Run provenance, environment, configuration, checkpoint and metrics, Stored metrics.json run artifact, Primary research metrics (Average Precision, Recall and F1) (+1 more)

### Community 21 - "Từ điển đặc trưng tài chính"
Cohesion: 0.25
Nodes (8): Company identifiers and metadata, Company size ratios, Liquidity and profitability ratios, Indicators relative to same-year sector medians, Solvency ratios, Turnover and cycle ratios, 131 V4FinBench financial features, Year-over-year growth ratios

### Community 23 - "Danh mục đặc trưng và tìm Parquet"
Cohesion: 0.33
Nodes (4): v4_task_parquet_path(), v4finbench_info(), catalog_features(), resolve_task_parquet()

### Community 24 - "Tích hợp và điều kiện chạy workflow"
Cohesion: 0.29
Nodes (5): any, requires, integrations, speckit_version, schema_version

### Community 26 - "Đầu vào duyệt đặc tả và kế hoạch"
Cohesion: 0.29
Nodes (7): inputs, speckit_review_plan_verdict, speckit_review_spec_verdict, default, type, default, type

### Community 27 - "Khai báo workflow"
Cohesion: 0.33
Nodes (6): workflow, author, description, id, name, version

### Community 29 - "Cấu hình xác nhận tích hợp"
Cohesion: 0.50
Nodes (4): integration, default, prompt, type

### Community 30 - "Đầu vào đặc tả của workflow"
Cohesion: 0.50
Nodes (4): spec, prompt, required, type

## Knowledge Gaps
- **63 isolated node(s):** `schema_version`, `id`, `name`, `version`, `author` (+58 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 186 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Studio · Flask and Jinja dashboard` connect `Bối cảnh, quyết định và tiến độ dự án` to `Khởi động Flask, API tương thích và health`, `Template và tài nguyên giao diện Studio`, `Gửi tác vụ từ Studio`, `Chọn ngưỡng, tập test khóa và kết quả run`?**
  _High betweenness centrality (0.032) - this node is a cross-community bridge._
- **What connects `schema_version`, `id`, `name` to the rest of the system?**
  _63 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Chuỗi tài chính, chia thời gian và huấn luyện` be split into smaller, more focused modules?**
  _Cohesion score 0.05 - nodes in this community are weakly interconnected._
- **Why does `Kaggle Cloud private kernel training` connect `Đặc tả 002 và giao diện chọn tỷ lệ` to `Kaggle Cloud, worker và kiểm thử Studio`, `Bối cảnh, quyết định và tiến độ dự án`, `Benchmark V4FinBench h2 và đặc tả 001`, `Chọn ngưỡng, tập test khóa và kết quả run`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **Should `Đặc tả 002 và giao diện chọn tỷ lệ` be split into smaller, more focused modules?**
  _Cohesion score 0.06440677966101695 - nodes in this community are weakly interconnected._
- **Why does `FinRiskAI Constitution v1.0.0` connect `Hiến chương và nguồn gốc dữ liệu` to `Đặc tả 002 và giao diện chọn tỷ lệ`, `Bối cảnh, quyết định và tiến độ dự án`, `Chống rò rỉ thời gian và thiết kế đối sánh`, `Chọn ngưỡng, tập test khóa và kết quả run`, `Chỉ số nghiên cứu và bằng chứng đánh giá`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Should `Kỹ năng và mẫu tài liệu Spec Kit` be split into smaller, more focused modules?**
  _Cohesion score 0.0880503144654088 - nodes in this community are weakly interconnected._