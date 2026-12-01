# E-Commerce Data Cleaning & Visualization Project

An end-to-end **Data Preprocessing, Exploratory Data Analysis (EDA), Visualization, and Storytelling** project built with Python (`Pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `SciPy`).

This project transforms a messy raw E-Commerce transactional dataset (`2,540` rows spanning **2024–2025**) into a verified, analysis-ready dataset (`2,425` orders across `33` engineered columns), generating publication-grade Matplotlib/Seaborn visual reports, an Executive KPI Dashboard, a storytelling Jupyter Notebook, and a standalone interactive HTML dashboard.

![Executive KPI Dashboard](outputs/charts/06_executive_kpi_dashboard.png)

---

## Project Structure

```text
Thiranex_Internship_task_2/
├── README.md                                          # Project documentation & key insights
├── requirements.txt                                   # Pinned Python dependencies
├── run_pipeline.py                                    # Single-command end-to-end pipeline runner
├── data/
│   ├── raw/
│   │   └── ecommerce_sales_raw.csv                    # Raw dataset with realistic data defects
│   └── cleaned/
│       └── ecommerce_sales_cleaned.csv                # Clean, validated, feature-engineered dataset
├── src/
│   ├── generate_raw_data.py                           # Reproducible raw dataset generator
│   ├── data_cleaning.py                               # Modular Pandas cleaning & audit pipeline
│   ├── visualize.py                                   # 6 Matplotlib/Seaborn visual reports & KPI dashboard
│   └── build_html_report.py                           # Standalone interactive HTML dashboard builder
├── notebooks/
│   └── ecommerce_data_cleaning_and_storytelling.ipynb # Step-by-step interactive storytelling notebook
├── outputs/
│   ├── cleaning_audit_summary.json                    # Quantified before/after data hygiene audit
│   ├── charts/                                        # High-resolution PNG charts (180 DPI)
│   │   ├── 01_data_quality_before_after.png
│   │   ├── 02_revenue_trend_seasonality.png
│   │   ├── 03_category_region_performance.png
│   │   ├── 04_discount_profit_outliers.png
│   │   ├── 05_customer_segment_rfm.png
│   │   └── 06_executive_kpi_dashboard.png
│   └── reports/
│       └── ecommerce_insights_report.html             # Interactive offline HTML visual report
└── tests/
    └── test_cleaning_pipeline.py                      # Automated data quality & integrity tests
```

---

## Data Cleaning & Preprocessing Highlights

| Hygiene Dimension | Raw State | Cleaning Action Applied | Verified Clean State |
| :--- | :--- | :--- | :--- |
| **Duplicates** | 65 exact rows + 25 partial `order_id` duplicates (90 total) | Dropped exact duplicates; ranked partial duplicates by field completeness to retain the richest record | **0** duplicate `order_id`s |
| **Missing Values** | 1,161 missing cells (including `"N/A"`, `"Unknown"`, `""`) | Entity-level imputation (`customer_id` → `region`/`segment`), sub-category/segment/region medians; preserved unrated reviews with `is_rated` flag | **0** unexpected NaNs (`336` unrated orders explicitly flagged) |
| **Categorical Noise** | 1,237 inconsistent entries (`NA`, `APAC`, `CORP`, `Small Biz`, `Canceled`) | Normalized whitespace/casing and mapped variants to canonical taxonomies | **100%** canonical labels |
| **Mixed Formats** | 400 currency price strings (`$1,299.99`, `USD 45.00`) & 4 date formats | Regex numeric parsing; multi-format date parser; dropped 25 rows with unrecoverable/missing dates | Clean `float64` & `datetime64` |
| **Outliers & Domain Bounds** | 185 anomalies (negative qty/price/days, 10x–50x price spikes, whole-% discounts `5–25`, ratings `0.0` / `6.5`) | Whole-% discount conversion (`53` rows); group-aware IQR (`Q3 + 3×IQR`) & domain validation with contextual median replacement | Clean domain ranges (`delivery_days`: `1–17d`) |

---

## Key Business Insights

1. **Steady Growth & Q4 Holiday Concentration**
   - Realized revenue totaled **$984,369.08** (`2,202` completed orders) with **$202,577.10** net profit (**20.6%** margin).
   - Annual revenue grew **+13.7% YoY** (`$460,688.18` in 2024 → `$523,680.90` in 2025), peaking at **$81,073** in December 2025.
   - November–December alone accounts for **24.3%** of annual realized revenue.

2. **Volume Leaders vs. Margin Engines**
   - **Electronics** dominates top-line revenue (**$586,152.72**, ~59.5% share) but carries the lowest net margin (**13.7%**).
   - **Beauty & Health (37.9%)** and **Home & Kitchen (32.4%)** generate the strongest net profit margins.

3. **The Discount Margin Trap**
   - Non-discounted orders (`0%`) average **+32.2%** profit margin and a **4.6%** return rate.
   - Deep discounts (`>25%`) push average profit margins **negative (-4.9%)** while raising return rates to **11.3%**.

4. **The Delivery Delay Cliff**
   - Fast deliveries (`1–4 days`) earn **4.40 ★** average ratings and **3.6%** return rates.
   - Delayed orders (`9+ days`) suffer a sharp rating drop to **2.84 ★** and a **20.6%** return rate (**5.7x higher**), concentrated in **Latin America** (`8.1d` avg, `11.8%` returns) and **Asia-Pacific** (`6.3d` avg, `7.8%` returns).

5. **Corporate Value & Pareto Concentration**
   - **Corporate** orders achieve **$708.63 AOV** vs. **$299.54** for Consumers, at a much lower return rate (**4.5%** vs. **7.0%**).
   - The **top 20% of customers** generate **70.1%** of total realized revenue.

---

## How to Run

### 1. Set Up the Virtual Environment
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
```powershell
.venv\Scripts\python.exe run_pipeline.py
```

### 3. Run Automated Data Quality Tests
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 4. Explore the Deliverables
- **Interactive HTML Dashboard:** Open `outputs/reports/ecommerce_insights_report.html` directly in any web browser (works completely offline with live Year/Region/Category/Segment filtering and sortable tables).
- **Storytelling Jupyter Notebook:** Open `notebooks/ecommerce_data_cleaning_and_storytelling.ipynb` in VS Code or Jupyter and select the `.venv` Python 3 kernel, then run all cells.
- **High-Resolution Charts:** Browse `outputs/charts/` for all 6 visual reports.

