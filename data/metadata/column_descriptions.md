# Dataset Column Reference

This document describes all 131 financial features in the V4 Group Corporate Bankruptcy dataset,
following the grouping used in the accompanying paper.
Each feature is assigned an identifier **X1–X131** for reference.
The base file `company_years.parquet` contains all features without labels.
The task files `company_years_h1.parquet` – `company_years_h6.parquet` additionally contain
the column `main_label` (binary: 1 = financially distressed within the prediction horizon).

---

## Company Identifiers & Metadata

| ID | Column | Description |
|----|--------|-------------|
| X1 | `country` | Country code: 0 = CZ, 1 = HU, 2 = PL, 3 = SK |
| X2 | `has_multiple_industries` | Whether the company is classified under more than one NAICS industry |
| X3 | `incorporation_date_1` | Primary incorporation date (encoded) |
| X4 | `incorporation_date_2` | Secondary incorporation date, if applicable (encoded) |
| X5 | `legal_form` | Legal entity form (encoded) |
| X6 | `naics_2digit` | 2-digit NAICS industry code |
| X7 | `naics_3digit` | 3-digit NAICS industry code |
| X8 | `number_of_employees` | Number of employees (encoded size band) |
| X9 | `operational_status` | Operational status code |
| X10 | `primary_naics_encoded` | Primary NAICS code (label-encoded integer) |
| X11 | `secondary_naics_encoded` | Secondary NAICS code (label-encoded integer) |
| X12 | `sector_1` | Primary EMIS sector code |
| X13 | `state` | Administrative state/region code (encoded) |
| X14 | `year` | Fiscal year of the financial report |

---

## Liquidity and Profitability Ratios

| ID | Column | Description |
|----|--------|-------------|
| X15 | `Cash/total_assets` | Cash and equivalents as a share of total assets |
| X16 | `Cash/total_operating_revenue` | Cash relative to total operating revenue |
| X17 | `Cash/sales` | Cash relative to sales |
| X18 | `Current_assets-inventories-receivables/short_term_liabilities` | Cash ratio — most liquid assets divided by short-term liabilities |
| X19 | `Current_assets-inventories/short_term_liabilities` | Quick ratio — current assets minus inventories divided by short-term liabilities |
| X20 | `Current_assets/total_operating_revenue` | Current assets relative to total operating revenue |
| X21 | `Current_assets/short_term_liabilities` | Current ratio — current assets divided by short-term liabilities |
| X22 | `EBIT/equity` | EBIT return on equity |
| X23 | `EBIT/financial_costs` | Interest coverage ratio (EBIT divided by financial costs) |
| X24 | `EBIT/total_assets` | EBIT return on assets |
| X25 | `EBIT/total_costs` | EBIT relative to total operating costs |
| X26 | `EBIT/total_liabilities` | EBIT relative to total liabilities (debt coverage) |
| X27 | `EBIT/total_operating_revenue` | EBIT margin |
| X28 | `EBITDA/fixed_assets` | EBITDA relative to fixed assets |
| X29 | `EBITDA/total_assets` | EBITDA return on assets |
| X30 | `EBITDA/total_operating_revenue` | EBITDA margin |
| X31 | `Gross_profit+depreciation/total_liabilities` | Gross profit plus depreciation relative to total liabilities |
| X32 | `Gross_profit/short_term_liabilities` | Gross profit relative to short-term liabilities |
| X33 | `Gross_profit/total_assets` | Gross profit return on assets |
| X34 | `Gross_profit/total_operating_revenue` | Gross profit margin |
| X35 | `Interest_expense/revenue` | Interest expense relative to revenue (financial burden) |
| X36 | `Inventories/working_capital` | Inventories as a fraction of working capital |
| X37 | `Net_profit+depreciation/current_liabilities` | Net profit plus depreciation relative to current liabilities |
| X38 | `Net_profit+depreciation/total_liabilities` | Net profit plus depreciation relative to total liabilities (proxy for cash-flow coverage) |
| X39 | `Net_profit/equity` | Return on Equity (ROE) |
| X40 | `Net_profit/fixed_assets` | Net profit relative to fixed assets |
| X41 | `Net_profit/inventories` | Net profit relative to inventories |
| X42 | `Net_profit/total_assets` | Return on Assets (ROA) |
| X43 | `Net_profit/total_operating_revenue` | Net profit margin |
| X44 | `Net_profit/current_assets` | Net profit relative to current assets |
| X45 | `Operational_expenses/short_term_liabilities` | Operational expenses relative to short-term liabilities |
| X46 | `Operational_expenses/total_liabilities` | Operational expenses relative to total liabilities |
| X47 | `Quick_assets/sales` | Quick assets (current assets minus inventories) relative to sales |
| X48 | `Retained_profit/short_term_liabilities` | Retained earnings relative to short-term liabilities |
| X49 | `Retained_profit/total_assets` | Retained earnings relative to total assets (Altman Z-score component) |
| X50 | `Working_capital` | Absolute working capital (current assets minus current liabilities) |
| X51 | `Working_capital/equity` | Working capital relative to equity |
| X52 | `Working_capital/fixed_assets` | Working capital relative to fixed assets |
| X53 | `Working_capital/total_operating_revenue` | Working capital relative to total operating revenue |
| X54 | `Working_capital/total_assets` | Working capital as a share of total assets |
| X55 | `Working_capital/total_liabilities` | Working capital relative to total liabilities |
| X56 | `Working_capital/sales` | Working capital relative to sales |
| X57 | `Cash_flow/sales` | Estimated operating cash flow relative to sales |
| X58 | `Cash_flow/total_debt` | Estimated operating cash flow relative to total debt |
| X59 | `Loss_flag` | Binary flag: 1 if net profit is negative |

---

## Turnover and Cycle Ratios

| ID | Column | Description |
|----|--------|-------------|
| X60 | `Cash_conversion_cycle` | Cash conversion cycle in days (operating cycle minus payables days) |
| X61 | `Inventories/total_operating_revenue` | Inventory holding period (fraction of annual revenue) |
| X62 | `Operating_cycle` | Operating cycle in days (receivables days + inventory days) |
| X63 | `Operating_expenses/sales` | Operating cost ratio (operating expenses divided by sales) |
| X64 | `Receivables_turnover_days` | Receivables collection period in days (receivables × 365 / revenue) |
| X65 | `Revenue/current_assets` | Revenue relative to current assets |
| X66 | `Revenue/long_term_liabilities` | Revenue relative to long-term liabilities |
| X67 | `Revenue/total_liabilities` | Revenue relative to total liabilities |
| X68 | `Short_term_liabilities_turnover_days` | Payables payment period in days (short-term liabilities × 365 / revenue) |
| X69 | `Total_operating_revenue/fixed_assets` | Fixed asset turnover ratio |
| X70 | `Total_operating_revenue/inventories` | Inventory turnover ratio |
| X71 | `Total_operating_revenue/receivables` | Receivables turnover ratio |
| X72 | `Total_operating_revenue/short_term_liabilities` | Revenue relative to short-term liabilities |
| X73 | `Total_operating_revenue/total_assets` | Asset turnover ratio |

---

## Solvency Ratios

| ID | Column | Description |
|----|--------|-------------|
| X74 | `Constant_capital/fixed_assets` | Permanent capital (equity + long-term liabilities) relative to fixed assets |
| X75 | `Constant_capital/total_assets` | Permanent capital relative to total assets |
| X76 | `Current_assets/total_liabilities` | Current assets relative to total liabilities |
| X77 | `Current_assets/total_operating_revenue` | Current assets relative to total operating revenue |
| X78 | `Current_liabilities/total_liabilities` | Current liabilities as a share of total liabilities (debt maturity) |
| X79 | `Current_liabilities/current_assets` | Inverse current ratio |
| X80 | `Current_liabilities/equity` | Current liabilities relative to equity |
| X81 | `Short_term_liabilities/total_assets` | Short-term liabilities as a share of total assets |
| X82 | `Equity-share_capital/fixed_assets` | Equity minus share capital relative to fixed assets |
| X83 | `Equity/fixed_assets` | Equity relative to fixed assets |
| X84 | `Equity/long_term_liabilities` | Equity relative to long-term liabilities |
| X85 | `Equity/sales` | Equity relative to sales |
| X86 | `Equity/total_assets` | Equity ratio — share of assets funded by equity |
| X87 | `Equity/total_liabilities` | Equity to total liabilities |
| X88 | `Equity_ratio_classification` | Categorical classification of the equity ratio (encoded) |
| X89 | `Fixed_assets/long_term_liabilities` | Fixed assets relative to long-term liabilities |
| X90 | `Fixed_assets/total_assets` | Fixed assets as a share of total assets (capital intensity) |
| X91 | `Inventories+receivables/equity` | Inventories and receivables relative to equity |
| X92 | `Inventory/current_liabilities` | Inventories relative to current liabilities |
| X93 | `Long_term_liabilities/current_assets` | Long-term liabilities relative to current assets |
| X94 | `Long_term_liabilities/equity` | Long-term debt to equity ratio |
| X95 | `Total_liabilities-cash/EBITDA` | Net debt (liabilities minus cash) relative to EBITDA |
| X96 | `Total_liabilities-cash/total_operating_revenue` | Net debt relative to total operating revenue |
| X97 | `Total_liabilities/total_assets` | Total leverage ratio |
| X98 | `Insolvency_flag` | Binary flag: 1 if total liabilities exceed total assets (negative equity) |

---

## Growth Ratios (Year-over-Year)

All growth ratios are computed as the ratio of the current year's value to the previous year's value.

| ID | Column | Description |
|----|--------|-------------|
| X99 | `Current_assets_growth` | Year-over-year growth in current assets |
| X100 | `Inventories_growth` | Year-over-year growth in inventories |
| X101 | `Net_profit_growth` | Year-over-year growth in net profit |
| X102 | `Operating_profit_growth` | Year-over-year growth in operating profit |
| X103 | `Operating_revenue_growth` | Year-over-year growth in operating revenue |
| X104 | `Receivables_growth` | Year-over-year growth in receivables |
| X105 | `Short_term_liabilities_growth` | Year-over-year growth in short-term liabilities |
| X106 | `Total_assets_growth` | Year-over-year growth in total assets |

---

## Company Size Ratios

| ID | Column | Description |
|----|--------|-------------|
| X107 | `Log_current_assets` | Natural logarithm of current assets |
| X108 | `Log_net_profit/gdp` | Log of net profit scaled by country GDP |
| X109 | `Log_operating_profit/gdp` | Log of operating profit scaled by country GDP |
| X110 | `Log_revenue/gdp` | Log of total operating revenue scaled by country GDP |
| X111 | `Log_total_liabilities` | Natural logarithm of total liabilities |
| X112 | `Logarithm_of_total_assets` | Natural logarithm of total assets |
| X113 | `Logarithm_of_total_assets/GDP` | Log of total assets scaled by country GDP (country-adjusted size) |
| X114 | `Logarithm_of_total_operating_revenue` | Natural logarithm of total operating revenue |

---

## Sector-Relative Indicators

Each feature in this group represents the **difference between the company's ratio and the industry sector median for that year**, measuring how a company deviates from its peers.

| ID | Column | Description |
|----|--------|-------------|
| X115 | `Cash_conversion_cycle_Sector` | Cash conversion cycle relative to sector median |
| X116 | `Current_liabilities*365/revenue_Sector` | Payables days relative to sector median |
| X117 | `Current_assets/current_liabilities_Sector` | Current ratio relative to sector median |
| X118 | `EBITDA_margin_Sector` | EBITDA margin relative to sector median |
| X119 | `Inventories*365/revenue_Sector` | Inventory days relative to sector median |
| X120 | `Net_profit/abs_equity_Sector` | Net profit / \|equity\| relative to sector median |
| X121 | `Net_profit/assets_Sector` | ROA relative to sector median |
| X122 | `Net_profit/current_assets_Sector` | Net profit / current assets relative to sector median |
| X123 | `Net_profit/fixed_assets_Sector` | Net profit / fixed assets relative to sector median |
| X124 | `Net_profit/sales_Sector` | Net profit margin relative to sector median |
| X125 | `Operating_cycle_Sector` | Operating cycle relative to sector median |
| X126 | `Receivables*365/revenue_Sector` | Receivables days relative to sector median |
| X127 | `Revenue/assets_Sector` | Asset turnover relative to sector median |
| X128 | `Revenue/fixed_assets_Sector` | Fixed asset turnover relative to sector median |
| X129 | `ST_financial_assets/current_liabilities_Sector` | Short-term financial assets / current liabilities relative to sector median |
| X130 | `ST_receivables_investments/current_liabilities_Sector` | Short-term receivables and investments / current liabilities relative to sector median |
| X131 | `Working_capital/assets_Sector` | Working capital / assets relative to sector median |

---

## Target Variable (task files only)

| Column | Description |
|--------|-------------|
| `main_label` | Binary target: **1** = company enters financial distress within the task prediction horizon; **0** = healthy. Present only in `company_years_h1.parquet` – `company_years_h6.parquet`. |
