"""
Master pipeline runner for the E-Commerce Data Cleaning & Visualization Project.

Executes all stages in order:
  1. Generate raw E-Commerce dataset (`data/raw/ecommerce_sales_raw.csv`)
  2. Clean, validate, deduplicate, treat outliers, and engineer features
     (`data/cleaned/ecommerce_sales_cleaned.csv`, `outputs/cleaning_audit_summary.json`)
  3. Generate Matplotlib & Seaborn visualization suite and Executive KPI Dashboard
     (`outputs/charts/*.png`)
  4. Build standalone interactive HTML visual report
     (`outputs/reports/ecommerce_insights_report.html`)
"""

from src import build_html_report, data_cleaning, generate_raw_data, visualize


def main() -> None:
    print("Step 1/4: Generating raw dataset...")
    generate_raw_data.main()
    print("\nStep 2/4: Running data cleaning & preprocessing pipeline...")
    data_cleaning.main()
    print("\nStep 3/4: Building Matplotlib & Seaborn visual suite & KPI dashboard...")
    visualize.main()
    print("\nStep 4/4: Generating standalone interactive HTML dashboard report...")
    build_html_report.build_report()
    print("\nAll pipeline stages completed successfully.")


if __name__ == "__main__":
    main()

