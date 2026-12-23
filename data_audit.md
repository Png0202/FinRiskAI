# Kiểm toán dữ liệu FinRiskAI

Ngày 05/12/2026.

## Nguồn và phạm vi

Đã tải và đọc toàn bộ `company_years_h2.parquet` từ [Kaggle](https://www.kaggle.com/datasets/sebastiantomczak10/v4-group-corporate-bankruptcy/data), 820,175,115 byte. SHA-256 `e9fa1b9cb51ea03f3f2582d08674d7b5039e32fb049363f8f2aa12e4dfc76eeb`. [Nhà phát hành](https://github.com/genwro-ai/V4FinBench#public-data) công bố CC BY 4.0 cho dữ liệu và định nghĩa h2 là dự báo trước một năm. Kiểm toán bằng DuckDB 2.0.1. Các nguồn khác vẫn là ứng viên, chưa xác minh.

## Tổng quan

- 996,500 dòng, 187,805 doanh nghiệp theo `emis_id`, 143 cột, năm 2006–2020. Số dòng thiếu khóa doanh nghiệp hoặc năm là 0.
- Thiếu 16,165,448/142,499,500 ô (11.34%). Đếm NULL và NaN trong cột số thực. Không quy giá trị 0 hay mã sentinel thành thiếu.
- 0 khóa doanh nghiệp–năm trùng, 0 dòng thừa theo khóa, 0 khóa có nhãn khác nhau và 0 dòng trùng toàn bộ cột.

| main_label | Số dòng |
| --- | --- |
| 0 | 993446 |
| 1 | 3054 |

### Phân bố theo năm

| Năm | Dòng | Dương | Âm | Tỷ lệ ô thiếu |
| --- | --- | --- | --- | --- |
| 2006 | 25797 | 21 | 25776 | 11.82% |
| 2007 | 37993 | 52 | 37941 | 9.10% |
| 2008 | 49796 | 99 | 49697 | 9.19% |
| 2009 | 54952 | 162 | 54790 | 8.66% |
| 2010 | 56616 | 146 | 56470 | 7.80% |
| 2011 | 61118 | 176 | 60942 | 10.93% |
| 2012 | 64909 | 180 | 64729 | 11.61% |
| 2013 | 66000 | 220 | 65780 | 11.70% |
| 2014 | 68754 | 257 | 68497 | 11.80% |
| 2015 | 69323 | 220 | 69103 | 11.75% |
| 2016 | 50177 | 163 | 50014 | 10.25% |
| 2017 | 100719 | 424 | 100295 | 18.60% |
| 2018 | 92139 | 565 | 91574 | 9.64% |
| 2019 | 103453 | 369 | 103084 | 10.03% |
| 2020 | 94754 | 0 | 94754 | 12.08% |

## Kiểm tra chuỗi

Sắp xếp theo doanh nghiệp và năm trên khóa duy nhất. Có 706,420 cặp kỳ liền nhau, 102,275 bước nhảy trên một năm ở 72,144 doanh nghiệp. Ngắt chuỗi tại khoảng trống, không nối qua năm thiếu.

| Số kỳ khác nhau | Số doanh nghiệp |
| --- | --- |
| 1 | 35129 |
| 2 | 32859 |
| 3 | 20499 |
| 4 | 16762 |
| 5 | 14601 |
| 6 | 9844 |
| 7 | 7784 |
| 8 | 6061 |
| 9 | 6276 |
| 10 | 5849 |
| 11 | 6417 |
| 12 | 5978 |
| 13 | 6654 |
| 14 | 8116 |
| 15 | 4976 |

| Độ dài liên tiếp tối thiểu | Doanh nghiệp đạt |
| --- | --- |
| 3 | 106964 |
| 6 | 47941 |
| 8 | 32020 |
| 10 | 21759 |
| 12 | 14812 |

Đếm cửa sổ kết thúc ở từng năm, dùng lịch sử liền kề của chính doanh nghiệp. Mốc validation 2015, test 2018 và nhãn quan sát đến hết 2021. Loại cửa sổ có năm đích nhãn chạm mốc tập tiếp theo. Mỗi ô ghi tổng / dương.

| Tập | 3 kỳ | 6 kỳ | 8 kỳ | 10 kỳ | 12 kỳ |
| --- | --- | --- | --- | --- | --- |
| loại tại biên | 79,074 / 268 | 51,173 / 165 | 36,901 / 105 | 14,621 / 36 | 8,248 / 13 |
| test | 151,281 / 374 | 63,089 / 137 | 50,674 / 103 | 42,575 / 81 | 34,635 / 68 |
| train | 214,680 / 483 | 63,813 / 103 | 13,058 / 18 | 0 / 0 | 0 / 0 |
| validation | 74,112 / 229 | 50,583 / 129 | 40,049 / 97 | 24,926 / 62 | 0 / 0 |

## Điều kiện chốt

Dùng nhãn phát hành `main_label` theo [định nghĩa của tác giả](https://arxiv.org/html/2605.10896v1#S3.SS2), đại diện kiệt quệ tài chính theo tiêu chí tổng hợp. Dữ liệu công khai không cho phép đối chiếu độc lập từng nhãn với hồ sơ EMIS gốc hoặc ngày công bố báo cáo. Tính phù hợp với VMD phụ thuộc độ dài cửa sổ, số mẫu dương còn lại và kiểm chứng thời điểm sẵn có của đặc trưng. Nếu cấu hình thực nghiệm không đạt các điều kiện này, cần báo giảng viên trước tuần 5 để điều chỉnh phạm vi.

**Kết luận có điều kiện.** Với mốc chia hiện tại, cửa sổ 3 và 6 kỳ có cả hai lớp trong ba tập, đủ để bắt đầu đối sánh có kiểm soát. Cửa sổ 8 kỳ chỉ còn 18 mẫu dương train. Cửa sổ 10 hoặc 12 kỳ không có mẫu train. Chưa chốt cấu hình VMD hoặc Transformer cần lịch sử dài. Nếu cửa sổ dài là yêu cầu bắt buộc và không có nguồn phù hợp, báo giảng viên trước tuần 5 để điều chỉnh phạm vi.

Năm 2020 có 94.754 dòng và 0 nhãn dương. Cần đánh giá theo từng năm để thấy ảnh hưởng của đặc điểm này. Bộ tạo chuỗi hiện tại cần được đối chiếu với quy tắc ngắt ở năm thiếu trước khi dùng kết quả huấn luyện làm đối sánh. Khi kiểm tra nguồn gốc thời gian, cuối năm tài chính chỉ là mốc quy ước và cần xác minh ngày chỉ tiêu có thể được biết.

## Thông tin tổng quan về dataset

V4FinBench tổng hợp báo cáo tài chính doanh nghiệp ở Ba Lan, Hungary, Séc và Slovakia. Bản công bố bao phủ **1.106.879 quan sát doanh nghiệp–năm**, **203.900 doanh nghiệp**, **131 đặc trưng** trong giai đoạn **2006–2021**. Sáu bài toán tương ứng dự báo từ năm hiện tại đến 5 năm sau. Tỷ lệ dương theo kỳ dự báo khoảng 0,19–0,36%. Dữ liệu phát hành theo CC BY 4.0. [Bài báo, mục 3](https://arxiv.org/html/2605.10896v1#S3) · [Nguồn và giấy phép](https://github.com/genwro-ai/V4FinBench#public-data)

Riêng tệp h2 đã kiểm toán có 996.500 dòng, 187.805 doanh nghiệp và 143 cột, gồm cả khóa, nhãn và metadata. Trong đó 3.054 dòng mang nhãn kiệt quệ trước một năm (0,306%). Khi đánh giá, cần đọc Precision và Recall cùng tỷ lệ này để hiểu số cảnh báo sai và số ca bị bỏ sót.

## Cấu hình nghiên cứu đề xuất

| Nhóm | Số cấu hình | Mô hình ứng viên |
| --- | ---: | --- |
| Baseline | 8 | Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, MLP, RiskLSTM, Transformer |
| Kết hợp | 5 | VMD–LSTM, Fuzzy–LSTM, VMD–Transformer, Fuzzy–Transformer, VMD–Fuzzy–LSTM |
| Đề xuất | 1 | VMD–Fuzzy–Transformer, dùng XAI để giải thích dự báo |

Đây là thiết kế đối sánh 14 cấu hình. Dự án đã ghi nhận kết quả RiskLSTM. Với từng độ dài cửa sổ, so sánh trên cùng doanh nghiệp–năm đủ lịch sử, đặc trưng và mốc chia. Fit tiền xử lý trên train, chọn checkpoint và ngưỡng F1 trên validation, sau đó khóa cấu hình trước khi đánh giá test.

Dùng PR-AUC theo Average Precision làm tiêu chí xếp hạng chính, đọc kèm Recall và F1. Báo cáo thêm Precision, ROC-AUC, Brier và ma trận nhầm lẫn. Thử bỏ riêng VMD và Fuzzy để đo đóng góp. So sánh độ nhạy với cửa sổ 3 và 6 năm liên tiếp, ghi số ca dương còn lại. Độ ổn định của VMD trên chuỗi ngắn là câu hỏi thực nghiệm. Đánh giá XAI qua độ ổn định của giải thích và các trường hợp dự báo sai.

## Công cụ tính Evaluation Metrics

Trong Studio, mở **Bộ dữ liệu → V4FinBench → Công cụ tính Evaluation Metrics** rồi chọn lần chạy và tập test hoặc validation. Công cụ đọc ma trận theo thứ tự nhãn 0, 1 từ `metrics.json` và hiển thị ngưỡng đã lưu trong `config.json`.

Ở tập test của lần chạy `lstm-bf65dc7bfb7c4a9286d82abf8bf95d6f`, ma trận có TP = 152, FP = 1622, FN = 429, TN = 205352. Trong 581 ca dương, mô hình phát hiện 152 ca. Precision đạt 8.57%, Recall đạt 26.16% và F1 đạt 12.91%. PR-AUC (Average Precision) 0.05746 và Brier 0.002711 là kết quả đã tính từ điểm dự báo khi đánh giá. [Kết quả nguồn](artifacts/lstm-bf65dc7bfb7c4a9286d82abf8bf95d6f/metrics.json)

## Schema thực đọc và tỷ lệ thiếu theo cột

| Cột | Kiểu | Số ô thiếu | Tỷ lệ |
| --- | --- | --- | --- |
| num | DOUBLE | 0 | 0.00% |
| country | BIGINT | 0 | 0.00% |
| company | VARCHAR | 0 | 0.00% |
| industry | VARCHAR | 0 | 0.00% |
| link | VARCHAR | 0 | 0.00% |
| emis_id | BIGINT | 0 | 0.00% |
| Current_assets/short_term_liabilities | DOUBLE | 32996 | 3.31% |
| Current_assets-inventories/short_term_liabilities | DOUBLE | 32996 | 3.31% |
| Current_assets-inventories-receivables/short_term_liabilities | DOUBLE | 32996 | 3.31% |
| Working_capital/total_assets | DOUBLE | 264 | 0.03% |
| Working_capital/fixed_assets | DOUBLE | 128923 | 12.94% |
| Working_capital | DOUBLE | 0 | 0.00% |
| Working_capital/total_operating_revenue | DOUBLE | 49457 | 4.96% |
| Working_capital/total_liabilities | DOUBLE | 30997 | 3.11% |
| Cash/total_assets | DOUBLE | 264 | 0.03% |
| Inventories/working_capital | DOUBLE | 1486 | 0.15% |
| Working_capital/equity | DOUBLE | 1007 | 0.10% |
| EBIT/total_liabilities | DOUBLE | 30997 | 3.11% |
| Gross_profit+depreciation/total_liabilities | DOUBLE | 30997 | 3.11% |
| Net_profit+depreciation/total_liabilities | DOUBLE | 30997 | 3.11% |
| Total_liabilities-cash/total_operating_revenue | DOUBLE | 49457 | 4.96% |
| Total_liabilities-cash/EBITDA | DOUBLE | 147604 | 14.81% |
| Net_profit+depreciation/current_liabilities | DOUBLE | 32996 | 3.31% |
| Net_profit/total_assets | DOUBLE | 264 | 0.03% |
| Gross_profit/total_assets | DOUBLE | 264 | 0.03% |
| EBIT/total_assets | DOUBLE | 264 | 0.03% |
| EBITDA/total_assets | DOUBLE | 264 | 0.03% |
| Net_profit/total_operating_revenue | DOUBLE | 49457 | 4.96% |
| Gross_profit/total_operating_revenue | DOUBLE | 49457 | 4.96% |
| EBIT/total_operating_revenue | DOUBLE | 49457 | 4.96% |
| EBITDA/total_operating_revenue | DOUBLE | 49457 | 4.96% |
| Net_profit/equity | DOUBLE | 1006 | 0.10% |
| EBIT/equity | DOUBLE | 1006 | 0.10% |
| EBIT/total_costs | DOUBLE | 16474 | 1.65% |
| EBIT/financial_costs | DOUBLE | 189870 | 19.05% |
| Net_profit/inventories | DOUBLE | 238009 | 23.88% |
| Net_profit/fixed_assets | DOUBLE | 128923 | 12.94% |
| EBITDA/fixed_assets | DOUBLE | 128923 | 12.94% |
| Retained_profit/total_assets | DOUBLE | 264 | 0.03% |
| Gross_profit/short_term_liabilities | DOUBLE | 32996 | 3.31% |
| Retained_profit/short_term_liabilities | DOUBLE | 32996 | 3.31% |
| Total_operating_revenue/total_assets | DOUBLE | 264 | 0.03% |
| Inventories/total_operating_revenue | DOUBLE | 49457 | 4.96% |
| Receivables_turnover_days | DOUBLE | 49457 | 4.96% |
| Short_term_liabilities_turnover_days | DOUBLE | 49457 | 4.96% |
| Total_operating_revenue/inventories | DOUBLE | 238009 | 23.88% |
| Total_operating_revenue/receivables | DOUBLE | 22830 | 2.29% |
| Total_operating_revenue/short_term_liabilities | DOUBLE | 32996 | 3.31% |
| Total_operating_revenue/fixed_assets | DOUBLE | 128923 | 12.94% |
| Operating_cycle | DOUBLE | 264 | 0.03% |
| Cash_conversion_cycle | DOUBLE | 6971 | 0.70% |
| Current_assets/total_operating_revenue | DOUBLE | 49457 | 4.96% |
| Cash/total_operating_revenue | DOUBLE | 49457 | 4.96% |
| Inventories+receivables/equity | DOUBLE | 1006 | 0.10% |
| Total_liabilities/total_assets | DOUBLE | 264 | 0.03% |
| Equity/total_liabilities | DOUBLE | 30997 | 3.11% |
| Equity/total_assets | DOUBLE | 264 | 0.03% |
| Equity_ratio_classification | DOUBLE | 264 | 0.03% |
| Equity/fixed_assets | DOUBLE | 128923 | 12.94% |
| Equity-share_capital/fixed_assets | DOUBLE | 264 | 0.03% |
| Constant_capital/total_assets | DOUBLE | 264 | 0.03% |
| Constant_capital/fixed_assets | DOUBLE | 128923 | 12.94% |
| Long_term_liabilities/equity | DOUBLE | 1006 | 0.10% |
| Current_assets/total_liabilities | DOUBLE | 30997 | 3.11% |
| Short_term_liabilities/total_assets | DOUBLE | 264 | 0.03% |
| Operational_expenses/short_term_liabilities | DOUBLE | 32996 | 3.31% |
| Operational_expenses/total_liabilities | DOUBLE | 30997 | 3.11% |
| Logarithm_of_total_assets | DOUBLE | 336 | 0.03% |
| Logarithm_of_total_operating_revenue | DOUBLE | 49479 | 4.97% |
| Logarithm_of_total_assets/GDP | DOUBLE | 336 | 0.03% |
| Operating_revenue_growth | DOUBLE | 300027 | 30.11% |
| Total_assets_growth | DOUBLE | 285114 | 28.61% |
| Current_assets_growth | DOUBLE | 285407 | 28.64% |
| Operating_profit_growth | DOUBLE | 315635 | 31.67% |
| Net_profit_growth | DOUBLE | 290625 | 29.16% |
| Inventories_growth | DOUBLE | 425043 | 42.65% |
| Receivables_growth | DOUBLE | 293094 | 29.41% |
| Short_term_liabilities_growth | DOUBLE | 292235 | 29.33% |
| state | DOUBLE | 0 | 0.00% |
| number_of_employees | DOUBLE | 71595 | 7.18% |
| legal_form | DOUBLE | 0 | 0.00% |
| operational_status | DOUBLE | 0 | 0.00% |
| incorporation_date_1 | DOUBLE | 0 | 0.00% |
| incorporation_date_2 | DOUBLE | 0 | 0.00% |
| sector_1 | DOUBLE | 0 | 0.00% |
| sector_2 | DOUBLE | 966434 | 96.98% |
| sector_3 | DOUBLE | 993438 | 99.69% |
| year | BIGINT | 0 | 0.00% |
| Net_profit/sales_Sector | DOUBLE | 19253 | 1.93% |
| Net_profit/assets_Sector | DOUBLE | 19033 | 1.91% |
| Net_profit/fixed_assets_Sector | DOUBLE | 19361 | 1.94% |
| Net_profit/abs_equity_Sector | DOUBLE | 19033 | 1.91% |
| Net_profit/current_assets_Sector | DOUBLE | 19035 | 1.91% |
| Current_assets/current_liabilities_Sector | DOUBLE | 15664 | 1.57% |
| ST_receivables_investments/current_liabilities_Sector | DOUBLE | 31148 | 3.13% |
| ST_financial_assets/current_liabilities_Sector | DOUBLE | 861539 | 86.46% |
| Working_capital/assets_Sector | DOUBLE | 15250 | 1.53% |
| Revenue/assets_Sector | DOUBLE | 49458 | 4.96% |
| Revenue/fixed_assets_Sector | DOUBLE | 49747 | 4.99% |
| Inventories*365/revenue_Sector | DOUBLE | 238036 | 23.89% |
| Receivables*365/revenue_Sector | DOUBLE | 22932 | 2.30% |
| Current_liabilities*365/revenue_Sector | DOUBLE | 33099 | 3.32% |
| EBITDA_margin_Sector | DOUBLE | 151639 | 15.22% |
| Cash_conversion_cycle_Sector | DOUBLE | 59967 | 6.02% |
| Operating_cycle_Sector | DOUBLE | 46886 | 4.71% |
| Interest_expense/revenue | DOUBLE | 60463 | 6.07% |
| Inventory/current_liabilities | DOUBLE | 33000 | 3.31% |
| Current_liabilities/equity | DOUBLE | 15060 | 1.51% |
| Long_term_liabilities/current_assets | DOUBLE | 15647 | 1.57% |
| Current_liabilities/current_assets | DOUBLE | 15633 | 1.57% |
| Insolvency_flag | BIGINT | 0 | 0.00% |
| Fixed_assets/long_term_liabilities | DOUBLE | 476513 | 47.82% |
| Operating_expenses/sales | DOUBLE | 60168 | 6.04% |
| Revenue/employee | DOUBLE | 996500 | 100.00% |
| Fixed_assets/employee | DOUBLE | 996500 | 100.00% |
| Loss_flag | BIGINT | 0 | 0.00% |
| Net_profit/current_assets | DOUBLE | 1869 | 0.19% |
| Current_assets/sales | DOUBLE | 60158 | 6.04% |
| Quick_assets/sales | DOUBLE | 60162 | 6.04% |
| Working_capital/sales | DOUBLE | 69219 | 6.95% |
| Cash/sales | DOUBLE | 70193 | 7.04% |
| Revenue/current_assets | DOUBLE | 1869 | 0.19% |
| Revenue/long_term_liabilities | DOUBLE | 476513 | 47.82% |
| Revenue/total_liabilities | DOUBLE | 17921 | 1.80% |
| Equity/sales | DOUBLE | 60158 | 6.04% |
| Log_revenue/gdp | DOUBLE | 49457 | 4.96% |
| Log_operating_profit/gdp | DOUBLE | 67836 | 6.81% |
| Log_net_profit/gdp | DOUBLE | 19032 | 1.91% |
| Log_current_assets | DOUBLE | 1869 | 0.19% |
| Log_total_liabilities | DOUBLE | 17921 | 1.80% |
| Cash_flow/total_debt | DOUBLE | 568155 | 57.02% |
| EBITDA/cash_flow | DOUBLE | 955000 | 95.84% |
| Cash_flow/sales | DOUBLE | 587141 | 58.92% |
| Fixed_assets/total_assets | DOUBLE | 264 | 0.03% |
| Current_liabilities/total_liabilities | DOUBLE | 29749 | 2.99% |
| Equity/long_term_liabilities | DOUBLE | 476513 | 47.82% |
| sector_4 | DOUBLE | 996331 | 99.98% |
| has_multiple_industries | BOOLEAN | 0 | 0.00% |
| naics_2digit | BIGINT | 0 | 0.00% |
| naics_3digit | BIGINT | 0 | 0.00% |
| primary_naics_encoded | BIGINT | 0 | 0.00% |
| secondary_naics_encoded | BIGINT | 0 | 0.00% |
| main_label | BIGINT | 0 | 0.00% |
