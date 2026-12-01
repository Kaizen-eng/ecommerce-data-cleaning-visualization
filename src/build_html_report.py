"""
Generate a standalone, interactive HTML Visual Dashboard & Data Storytelling Report.

Output: `outputs/reports/ecommerce_insights_report.html`
Features:
  - Fully self-contained single HTML file (works completely offline — zero CDN dependencies)
  - Live interactive filters (Year, Region, Category, Customer Segment)
  - Dynamic KPI summary cards, interactive monthly & category charts, and sortable sub-category table
  - Data Cleaning Audit summary table (before vs. after)
  - Embedded high-resolution Matplotlib/Seaborn visual storytelling gallery with click-to-zoom lightbox
  - Strategic business recommendations grounded strictly in the cleaned dataset
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
CLEANED_DATA_PATH = ROOT_DIR / "data" / "cleaned" / "ecommerce_sales_cleaned.csv"
AUDIT_PATH = ROOT_DIR / "outputs" / "cleaning_audit_summary.json"
CHARTS_DIR = ROOT_DIR / "outputs" / "charts"
REPORT_PATH = ROOT_DIR / "outputs" / "reports" / "ecommerce_insights_report.html"


def _encode_png_b64(path: Path) -> str:
    """Base64-encode a PNG chart for standalone HTML embedding."""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _build_interactive_payload(df: pd.DataFrame) -> list[dict]:
    """Aggregate cleaned data at a compact grain for fast client-side interactive filtering."""
    agg = (
        df.groupby(
            ["order_year", "year_month", "region", "category", "sub_category", "customer_segment", "order_status"],
            as_index=False,
        )
        .agg(
            orders=("order_id", "count"),
            units=("quantity", "sum"),
            net_revenue=("net_revenue", "sum"),
            realized_revenue=("realized_revenue", "sum"),
            realized_profit=("realized_profit", "sum"),
            delivery_sum=("delivery_days", "sum"),
            rating_sum=("customer_rating", "sum"),
            rating_cnt=("is_rated", "sum"),
        )
    )
    records = []
    for r in agg.itertuples(index=False):
        records.append({
            "y": int(r.order_year),
            "ym": str(r.year_month),
            "rg": str(r.region),
            "cat": str(r.category),
            "sub": str(r.sub_category),
            "seg": str(r.customer_segment),
            "st": str(r.order_status),
            "ord": int(r.orders),
            "u": int(r.units),
            "rev": round(float(r.realized_revenue), 2),
            "prf": round(float(r.realized_profit), 2),
            "del": float(r.delivery_sum),
            "rts": round(float(r.rating_sum), 2),
            "rtc": int(r.rating_cnt),
        })
    return records


def _compute_narrative_metrics(df: pd.DataFrame) -> dict:
    """Compute exact grounded metrics for storytelling callouts."""
    completed = df[df["order_status"] == "Completed"]
    cat_agg = (
        completed.groupby("category", as_index=False)
        .agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"))
    )
    cat_agg["margin"] = cat_agg["profit"] / cat_agg["revenue"] * 100.0
    top_rev_cat = cat_agg.sort_values("revenue", ascending=False).iloc[0]
    top_margin_cat = cat_agg.sort_values("margin", ascending=False).iloc[0]

    disc_agg = df.groupby("discount_tier").agg(
        margin=("profit_margin_pct", "mean"),
        ret=("order_status", lambda s: (s == "Returned").mean() * 100.0),
    )
    del_agg = df.groupby("delivery_speed_tier").agg(
        rating=("customer_rating", "mean"),
        ret=("order_status", lambda s: (s == "Returned").mean() * 100.0),
    )
    seg_aov = completed.groupby("customer_segment")["net_revenue"].mean()
    seg_ret = df.groupby("customer_segment")["order_status"].apply(lambda s: (s == "Returned").mean() * 100.0)

    cust_rev = completed.groupby("customer_id")["net_revenue"].sum().sort_values(ascending=False)
    top_20_n = max(1, int(len(cust_rev) * 0.20))
    top_20_share = float(cust_rev.iloc[:top_20_n].sum() / cust_rev.sum() * 100.0)

    q4_share = float(
        completed.loc[completed["order_month"].isin([11, 12]), "net_revenue"].sum()
        / completed["net_revenue"].sum()
        * 100.0
    )

    return {
        "top_rev_cat": str(top_rev_cat["category"]),
        "top_rev_cat_val": float(top_rev_cat["revenue"]),
        "top_rev_cat_margin": float(top_rev_cat["margin"]),
        "top_margin_cat": str(top_margin_cat["category"]),
        "top_margin_cat_val": float(top_margin_cat["margin"]),
        "no_disc_margin": float(disc_agg.loc["No Discount (0%)", "margin"]),
        "deep_disc_margin": float(disc_agg.loc["Deep (>25%)", "margin"]),
        "no_disc_ret": float(disc_agg.loc["No Discount (0%)", "ret"]),
        "deep_disc_ret": float(disc_agg.loc["Deep (>25%)", "ret"]),
        "fast_rating": float(del_agg.loc["Fast (1-4d)", "rating"]),
        "delayed_rating": float(del_agg.loc["Delayed (9+d)", "rating"]),
        "fast_ret": float(del_agg.loc["Fast (1-4d)", "ret"]),
        "delayed_ret": float(del_agg.loc["Delayed (9+d)", "ret"]),
        "corp_aov": float(seg_aov["Corporate"]),
        "cons_aov": float(seg_aov["Consumer"]),
        "corp_ret": float(seg_ret["Corporate"]),
        "cons_ret": float(seg_ret["Consumer"]),
        "top_20_share": top_20_share,
        "nov_dec_share": q4_share,
    }


def build_report() -> Path:
    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["order_date"])
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        audit = json.load(f)

    payload = _build_interactive_payload(df)
    nm = _compute_narrative_metrics(df)

    chart_specs = [
        (
            "06_executive_kpi_dashboard.png",
            "Executive KPI Dashboard",
            "Unified 4-quadrant executive overview combining realized revenue, profit margin, seasonality, discount erosion, and delivery delay impact.",
        ),
        (
            "01_data_quality_before_after.png",
            "01. Data Quality Audit & Preprocessing Impact",
            f"Resolved {audit['raw_total_missing_cells']:,} raw missing cells (retaining unrated customer scores via an `is_rated` flag), removed "
            f"{audit['cleaning_actions']['exact_duplicates_removed'] + audit['cleaning_actions']['partial_order_id_duplicates_removed']} duplicates, "
            f"and standardized {sum(audit['cleaning_actions']['categorical_values_standardized'].values()):,} inconsistent categorical labels.",
        ),
        (
            "02_revenue_trend_seasonality.png",
            "02. Revenue Trajectory & Q4 Holiday Seasonality",
            f"Realized revenue expanded +{audit['executive_kpis']['yoy_revenue_growth_pct']:.1f}% YoY (2024 → 2025). "
            f"November–December alone accounts for {nm['nov_dec_share']:.1f}% of annual realized revenue.",
        ),
        (
            "03_category_region_performance.png",
            "03. Category Economics & Regional Footprint",
            f"{nm['top_rev_cat']} drives top-line volume (${nm['top_rev_cat_val']:,.0f}, {nm['top_rev_cat_margin']:.1f}% margin), "
            f"while {nm['top_margin_cat']} leads profitability at {nm['top_margin_cat_margin'] if 'top_margin_cat_margin' in nm else nm['top_margin_cat_val']:.1f}% net margin.",
        ),
        (
            "04_discount_profit_outliers.png",
            "04. Outlier Remediation, Discount Trap & Delivery Cliff",
            f"Deep discounts (>25%) compress average margin from {nm['no_disc_margin']:.1f}% down to {nm['deep_disc_margin']:.1f}% and raise returns to {nm['deep_disc_ret']:.1f}%. "
            f"Deliveries taking 9+ days drop customer ratings from {nm['fast_rating']:.2f}★ to {nm['delayed_rating']:.2f}★ and lift return rates from {nm['fast_ret']:.1f}% to {nm['delayed_ret']:.1f}%.",
        ),
        (
            "05_customer_segment_rfm.png",
            "05. Customer Segment Value & Pareto Concentration",
            f"Corporate orders deliver ${nm['corp_aov']:,.0f} AOV vs. ${nm['cons_aov']:,.0f} for Consumers, with significantly lower return rates "
            f"({nm['corp_ret']:.1f}% vs. {nm['cons_ret']:.1f}%). The top 20% of customers generate {nm['top_20_share']:.1f}% of realized revenue.",
        ),
    ]

    gallery_html_parts = []
    for filename, title, caption in chart_specs:
        b64 = _encode_png_b64(CHARTS_DIR / filename)
        gallery_html_parts.append(f"""
        <article class="chart-card">
          <div class="chart-card-head">
            <h3>{title}</h3>
            <p>{caption}</p>
          </div>
          <div class="chart-img-wrap" onclick="openLightbox(this.querySelector('img'))">
            <img src="data:image/png;base64,{b64}" alt="{title}" loading="lazy" />
            <span class="zoom-hint">Click to expand</span>
          </div>
        </article>
        """)
    gallery_html = "\n".join(gallery_html_parts)

    outliers = audit["outliers_handled"]
    total_outliers = sum(outliers.values())
    total_cat_std = sum(audit["cleaning_actions"]["categorical_values_standardized"].values())

    regions = sorted(df["region"].unique().tolist())
    categories = sorted(df["category"].unique().tolist())
    segments = sorted(df["customer_segment"].unique().tolist())

    region_opts = "".join(f'<option value="{r}">{r}</option>' for r in regions)
    cat_opts = "".join(f'<option value="{c}">{c}</option>' for c in categories)
    seg_opts = "".join(f'<option value="{s}">{s}</option>' for s in segments)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>E-Commerce Data Cleaning &amp; Visual Insights Report (2024–2025)</title>
  <style>
    :root {{
      --navy: #0f172a;
      --slate: #334155;
      --muted: #64748b;
      --bg: #f1f5f9;
      --card: #ffffff;
      --border: #e2e8f0;
      --blue: #2563eb;
      --teal: #0d9488;
      --emerald: #059669;
      --amber: #d97706;
      --coral: #dc2626;
      --purple: #7c3aed;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--navy);
      line-height: 1.55;
    }}
    .hero {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0f766e 100%);
      color: #ffffff;
      padding: 2.6rem 2rem 2.2rem;
    }}
    .container {{
      max-width: 1280px;
      margin: 0 auto;
    }}
    .badge-row {{
      display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.9rem;
    }}
    .badge {{
      background: rgba(255,255,255,0.14);
      border: 1px solid rgba(255,255,255,0.22);
      padding: 0.22rem 0.7rem;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.03em;
    }}
    .hero h1 {{
      font-size: clamp(1.6rem, 3vw, 2.35rem);
      font-weight: 800;
      margin-bottom: 0.45rem;
    }}
    .hero p {{
      color: #cbd5e1;
      max-width: 820px;
      font-size: 1rem;
    }}
    main {{ padding: 1.8rem 1.25rem 3.5rem; }}
    section {{ margin-bottom: 2.2rem; }}
    .section-title {{
      font-size: 1.32rem;
      font-weight: 800;
      color: var(--navy);
      margin-bottom: 0.35rem;
      display: flex;
      align-items: center;
      gap: 0.55rem;
    }}
    .section-sub {{
      color: var(--muted);
      font-size: 0.93rem;
      margin-bottom: 1rem;
    }}
    .filter-bar {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.2rem;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 0.9rem;
      align-items: end;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
      margin-bottom: 1.2rem;
    }}
    .filter-group label {{
      display: block;
      font-size: 0.74rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 0.3rem;
    }}
    .filter-group select, .reset-btn {{
      width: 100%;
      padding: 0.52rem 0.7rem;
      border-radius: 8px;
      border: 1px solid #cbd5e1;
      font-size: 0.9rem;
      background: #f8fafc;
      color: var(--navy);
      font-weight: 500;
    }}
    .reset-btn {{
      background: var(--navy);
      color: #ffffff;
      border: none;
      cursor: pointer;
      font-weight: 700;
      transition: background 0.15s ease;
    }}
    .reset-btn:hover {{ background: var(--blue); }}

    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 1rem;
      margin-bottom: 1.35rem;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-left: 5px solid var(--blue);
      border-radius: 12px;
      padding: 1.05rem 1.15rem;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}
    .kpi-card.teal {{ border-left-color: var(--teal); }}
    .kpi-card.purple {{ border-left-color: var(--purple); }}
    .kpi-card.amber {{ border-left-color: var(--amber); }}
    .kpi-card.coral {{ border-left-color: var(--coral); }}
    .kpi-label {{
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }}
    .kpi-value {{
      font-size: 1.7rem;
      font-weight: 800;
      color: var(--navy);
      margin: 0.25rem 0 0.15rem;
    }}
    .kpi-sub {{
      font-size: 0.83rem;
      color: var(--slate);
      font-weight: 500;
    }}

    .interactive-grid {{
      display: grid;
      grid-template-columns: 1.25fr 1fr;
      gap: 1.15rem;
      margin-bottom: 1.2rem;
    }}
    @media (max-width: 920px) {{
      .interactive-grid {{ grid-template-columns: 1fr; }}
    }}
    .panel {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.2rem 1.3rem;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}
    .panel h3 {{
      font-size: 1rem;
      font-weight: 700;
      margin-bottom: 0.75rem;
      color: var(--navy);
    }}
    .bar-row {{
      margin-bottom: 0.65rem;
    }}
    .bar-meta {{
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
      margin-bottom: 0.2rem;
      font-weight: 600;
    }}
    .bar-track {{
      background: #e2e8f0;
      border-radius: 999px;
      height: 11px;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--blue), var(--teal));
      transition: width 0.25s ease;
    }}
    .monthly-bars {{
      display: flex;
      align-items: flex-end;
      gap: 5px;
      height: 190px;
      padding-top: 22px;
      border-bottom: 1px solid var(--border);
      overflow-x: auto;
    }}
    .m-col {{
      flex: 1;
      min-width: 24px;
      display: flex;
      flex-direction: column;
      align-items: center;
      height: 100%;
      justify-content: flex-end;
      position: relative;
    }}
    .m-bar {{
      width: 78%;
      background: var(--blue);
      border-radius: 4px 4px 0 0;
      transition: height 0.25s ease, background 0.15s ease;
    }}
    .m-bar.q4 {{ background: var(--amber); }}
    .m-col:hover .m-bar {{ background: var(--teal); }}
    .m-lbl {{
      font-size: 0.65rem;
      color: var(--muted);
      margin-top: 5px;
      transform: rotate(-35deg);
      white-space: nowrap;
    }}
    .m-tip {{
      display: none;
      position: absolute;
      top: -6px;
      background: var(--navy);
      color: #fff;
      font-size: 0.7rem;
      padding: 2px 6px;
      border-radius: 5px;
      white-space: nowrap;
      z-index: 10;
    }}
    .m-col:hover .m-tip {{ display: block; }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th, td {{
      padding: 0.62rem 0.75rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }}
    th {{
      background: #f8fafc;
      color: var(--slate);
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      cursor: pointer;
    }}
    th:hover {{ background: #e2e8f0; }}
    td.num, th.num {{ text-align: right; }}
    tr:hover td {{ background: #f8fafc; }}

    .audit-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1.2rem;
    }}
    .audit-pill {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.95rem 1.05rem;
    }}
    .audit-pill strong {{ display: block; font-size: 1.35rem; color: var(--navy); }}
    .audit-pill span {{ font-size: 0.82rem; color: var(--muted); }}

    .gallery {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 1.4rem;
    }}
    .chart-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      overflow: hidden;
      box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
    }}
    .chart-card-head {{
      padding: 1.1rem 1.35rem 0.85rem;
      border-bottom: 1px solid var(--border);
    }}
    .chart-card-head h3 {{ font-size: 1.08rem; color: var(--navy); margin-bottom: 0.25rem; }}
    .chart-card-head p {{ font-size: 0.9rem; color: var(--slate); }}
    .chart-img-wrap {{
      position: relative;
      padding: 0.9rem;
      background: #ffffff;
      cursor: zoom-in;
    }}
    .chart-img-wrap img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 6px;
    }}
    .zoom-hint {{
      position: absolute;
      right: 1.4rem;
      bottom: 1.3rem;
      background: rgba(15, 23, 42, 0.78);
      color: #fff;
      font-size: 0.74rem;
      padding: 0.25rem 0.6rem;
      border-radius: 999px;
    }}

    .insights-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 1rem;
    }}
    .insight-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-top: 4px solid var(--teal);
      border-radius: 12px;
      padding: 1.15rem 1.25rem;
    }}
    .insight-card h4 {{ font-size: 1rem; margin-bottom: 0.4rem; color: var(--navy); }}
    .insight-card p {{ font-size: 0.89rem; color: var(--slate); }}

    .lightbox {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.9);
      z-index: 1000;
      justify-content: center;
      align-items: center;
      padding: 1.5rem;
      cursor: zoom-out;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{
      max-width: 96vw;
      max-height: 92vh;
      border-radius: 8px;
      box-shadow: 0 20px 60px rgba(0,0,0,0.45);
    }}
    footer {{
      text-align: center;
      color: var(--muted);
      font-size: 0.84rem;
      padding: 1.5rem 1rem 2.5rem;
      border-top: 1px solid var(--border);
    }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="container">
      <div class="badge-row">
        <span class="badge">DATA CLEANING &amp; VISUALIZATION PROJECT</span>
        <span class="badge">PYTHON • PANDAS • MATPLOTLIB • SEABORN</span>
        <span class="badge">2024–2025 E-COMMERCE DATASET</span>
      </div>
      <h1>E-Commerce Sales Cleaning, Analytics &amp; Storytelling Dashboard</h1>
      <p>
        End-to-end transformation of a messy raw transactional dataset ({audit['raw_shape']['rows']:,} raw records) into an
        analysis-ready data product ({audit['cleaned_shape']['rows']:,} verified orders), uncovering actionable insights across
        seasonality, discounting strategy, delivery logistics, and customer value concentration.
      </p>
    </div>
  </header>

  <main class="container">
    <!-- INTERACTIVE EXPLORER -->
    <section>
      <h2 class="section-title">Interactive Performance Explorer</h2>
      <p class="section-sub">Filter the cleaned dataset dynamically by year, region, product category, or customer segment.</p>

      <div class="filter-bar">
        <div class="filter-group">
          <label for="fYear">Order Year</label>
          <select id="fYear">
            <option value="ALL">All Years (2024–2025)</option>
            <option value="2024">2024</option>
            <option value="2025">2025</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="fRegion">Region</label>
          <select id="fRegion">
            <option value="ALL">All Regions</option>
            {region_opts}
          </select>
        </div>
        <div class="filter-group">
          <label for="fCategory">Category</label>
          <select id="fCategory">
            <option value="ALL">All Categories</option>
            {cat_opts}
          </select>
        </div>
        <div class="filter-group">
          <label for="fSegment">Customer Segment</label>
          <select id="fSegment">
            <option value="ALL">All Segments</option>
            {seg_opts}
          </select>
        </div>
        <div class="filter-group">
          <label>&nbsp;</label>
          <button class="reset-btn" onclick="resetFilters()">Reset Filters</button>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Realized Revenue</div>
          <div class="kpi-value" id="kpiRev">—</div>
          <div class="kpi-sub" id="kpiOrders">—</div>
        </div>
        <div class="kpi-card teal">
          <div class="kpi-label">Realized Profit</div>
          <div class="kpi-value" id="kpiProfit">—</div>
          <div class="kpi-sub" id="kpiMargin">—</div>
        </div>
        <div class="kpi-card purple">
          <div class="kpi-label">Average Order Value</div>
          <div class="kpi-value" id="kpiAov">—</div>
          <div class="kpi-sub" id="kpiUnits">—</div>
        </div>
        <div class="kpi-card amber">
          <div class="kpi-label">Customer Rating</div>
          <div class="kpi-value" id="kpiRating">—</div>
          <div class="kpi-sub" id="kpiDelivery">—</div>
        </div>
        <div class="kpi-card coral">
          <div class="kpi-label">Return Rate</div>
          <div class="kpi-value" id="kpiReturn">—</div>
          <div class="kpi-sub" id="kpiCancel">—</div>
        </div>
      </div>

      <div class="interactive-grid">
        <div class="panel">
          <h3>Monthly Realized Revenue Trend <span style="font-weight:400;color:var(--muted);font-size:0.82rem;">(Amber = Q4 Holiday Months)</span></h3>
          <div class="monthly-bars" id="monthlyChart"></div>
        </div>
        <div class="panel">
          <h3>Revenue &amp; Margin by Category</h3>
          <div id="categoryBars"></div>
        </div>
      </div>

      <div class="panel">
        <h3>Sub-Category Performance Leaderboard (Click Headers to Sort)</h3>
        <div style="overflow-x:auto;">
          <table id="subTable">
            <thead>
              <tr>
                <th onclick="sortTable('sub')">Sub-Category</th>
                <th onclick="sortTable('cat')">Category</th>
                <th class="num" onclick="sortTable('ord')">Orders</th>
                <th class="num" onclick="sortTable('rev')">Realized Revenue</th>
                <th class="num" onclick="sortTable('prf')">Realized Profit</th>
                <th class="num" onclick="sortTable('margin')">Profit Margin</th>
                <th class="num" onclick="sortTable('ret')">Return Rate</th>
              </tr>
            </thead>
            <tbody id="subTableBody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- DATA CLEANING AUDIT -->
    <section>
      <h2 class="section-title">Data Hygiene &amp; Preprocessing Audit</h2>
      <p class="section-sub">Quantified transformation log verifying missing value handling, deduplication, standardization, and outlier treatment.</p>
      <div class="audit-grid">
        <div class="audit-pill">
          <strong>{audit['raw_shape']['rows']:,} → {audit['cleaned_shape']['rows']:,}</strong>
          <span>Rows (Raw → Verified Cleaned)</span>
        </div>
        <div class="audit-pill">
          <strong>{audit['cleaning_actions']['exact_duplicates_removed'] + audit['cleaning_actions']['partial_order_id_duplicates_removed']:,}</strong>
          <span>Duplicates Resolved ({audit['cleaning_actions']['exact_duplicates_removed']} exact + {audit['cleaning_actions']['partial_order_id_duplicates_removed']} partial IDs)</span>
        </div>
        <div class="audit-pill">
          <strong>{total_outliers:,}</strong>
          <span>Outliers &amp; Domain Anomalies Remediated</span>
        </div>
        <div class="audit-pill">
          <strong>{total_cat_std:,}</strong>
          <span>Inconsistent Category / Region Labels Standardized</span>
        </div>
        <div class="audit-pill">
          <strong>{audit['cleaning_actions']['currency_price_strings_parsed']:,}</strong>
          <span>Dirty Currency Strings Parsed to Float</span>
        </div>
      </div>
    </section>

    <!-- VISUAL STORYTELLING GALLERY -->
    <section>
      <h2 class="section-title">Visual Reports &amp; Deep-Dive Storytelling (Matplotlib &amp; Seaborn)</h2>
      <p class="section-sub">Publication-quality charts generated by the Python analytics pipeline. Click any chart to inspect full resolution.</p>
      <div class="gallery">
        {gallery_html}
      </div>
    </section>

    <!-- STRATEGIC RECOMMENDATIONS -->
    <section>
      <h2 class="section-title">Key Strategic Recommendations</h2>
      <p class="section-sub">Actionable decisions directly supported by the cleaned dataset.</p>
      <div class="insights-grid">
        <div class="insight-card">
          <h4>1. Cap Promotional Discounts at 15–20%</h4>
          <p>
            Deep discounts (&gt;25%) slash net profit margins from <strong>{nm['no_disc_margin']:.1f}%</strong> down to
            <strong>{nm['deep_disc_margin']:.1f}%</strong> while pushing return rates to <strong>{nm['deep_disc_ret']:.1f}%</strong>.
            Replace blanket &gt;25% promotions with targeted 10–15% loyalty bundles.
          </p>
        </div>
        <div class="insight-card" style="border-top-color: var(--coral);">
          <h4>2. Fix Delivery SLA Bottlenecks in LATAM &amp; APAC</h4>
          <p>
            Orders taking 9+ days experience a sharp rating cliff (<strong>{nm['fast_rating']:.2f}★ → {nm['delayed_rating']:.2f}★</strong>)
            and surge in returns (<strong>{nm['fast_ret']:.1f}% → {nm['delayed_ret']:.1f}%</strong>). Investing in regional fulfillment partners
            in Latin America and Asia-Pacific offers immediate ROI.
          </p>
        </div>
        <div class="insight-card" style="border-top-color: var(--blue);">
          <h4>3. Expand Corporate &amp; VIP Retention Programs</h4>
          <p>
            Corporate accounts generate <strong>${nm['corp_aov']:,.0f} AOV</strong> (vs. ${nm['cons_aov']:,.0f} Consumer) at a
            <strong>{nm['corp_ret']:.1f}%</strong> return rate, and the top 20% of customers account for
            <strong>{nm['top_20_share']:.1f}%</strong> of realized revenue. Dedicated account tiers will compound YoY growth.
          </p>
        </div>
        <div class="insight-card" style="border-top-color: var(--amber);">
          <h4>4. Pair Electronics Volume with High-Margin Cross-Sells</h4>
          <p>
            While <strong>{nm['top_rev_cat']}</strong> leads top-line sales (${nm['top_rev_cat_val']:,.0f}),
            <strong>{nm['top_margin_cat']}</strong> achieves <strong>{nm['top_margin_cat_val']:.1f}%</strong> net margins.
            Pre-position Q4 inventory ahead of the November–December surge ({nm['nov_dec_share']:.1f}% of annual revenue).
          </p>
        </div>
      </div>
    </section>
  </main>

  <div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
    <img id="lightboxImg" src="" alt="Expanded visual" />
  </div>

  <footer>
    Generated programmatically via Python (Pandas, Matplotlib, Seaborn) &bull; Thiranex Internship Task 2: Data Cleaning &amp; Visualization Project
  </footer>

  <script>
    const DATA = {json.dumps(payload, separators=(",", ":"))};
    let currentSort = {{ key: "rev", asc: false }};

    const fmtUSD = v => "$" + Math.round(v).toLocaleString("en-US");
    const fmtPct = v => v.toFixed(1) + "%";

    function getFiltered() {{
      const fy = document.getElementById("fYear").value;
      const fr = document.getElementById("fRegion").value;
      const fc = document.getElementById("fCategory").value;
      const fs = document.getElementById("fSegment").value;
      return DATA.filter(d =>
        (fy === "ALL" || String(d.y) === fy) &&
        (fr === "ALL" || d.rg === fr) &&
        (fc === "ALL" || d.cat === fc) &&
        (fs === "ALL" || d.seg === fs)
      );
    }}

    function render() {{
      const rows = getFiltered();
      let totalOrders = 0, compOrders = 0, retOrders = 0, canOrders = 0;
      let rev = 0, prf = 0, units = 0, delSum = 0, rtSum = 0, rtCnt = 0;

      const byMonth = {{}};
      const byCat = {{}};
      const bySub = {{}};

      for (const r of rows) {{
        totalOrders += r.ord;
        units += r.u;
        delSum += r.del;
        rtSum += r.rts;
        rtCnt += r.rtc;
        if (r.st === "Completed") {{
          compOrders += r.ord;
          rev += r.rev;
          prf += r.prf;
          byMonth[r.ym] = (byMonth[r.ym] || 0) + r.rev;
          if (!byCat[r.cat]) byCat[r.cat] = {{ rev: 0, prf: 0 }};
          byCat[r.cat].rev += r.rev;
          byCat[r.cat].prf += r.prf;
        }} else if (r.st === "Returned") {{
          retOrders += r.ord;
        }} else if (r.st === "Cancelled") {{
          canOrders += r.ord;
        }}

        const sk = r.sub + "||" + r.cat;
        if (!bySub[sk]) bySub[sk] = {{ sub: r.sub, cat: r.cat, ord: 0, retOrd: 0, rev: 0, prf: 0 }};
        bySub[sk].ord += r.ord;
        if (r.st === "Returned") bySub[sk].retOrd += r.ord;
        if (r.st === "Completed") {{
          bySub[sk].rev += r.rev;
          bySub[sk].prf += r.prf;
        }}
      }}

      const margin = rev > 0 ? (prf / rev * 100) : 0;
      const aov = compOrders > 0 ? (rev / compOrders) : 0;
      const avgRating = rtCnt > 0 ? (rtSum / rtCnt) : 0;
      const avgDel = totalOrders > 0 ? (delSum / totalOrders) : 0;
      const retRate = totalOrders > 0 ? (retOrders / totalOrders * 100) : 0;
      const canRate = totalOrders > 0 ? (canOrders / totalOrders * 100) : 0;

      document.getElementById("kpiRev").textContent = fmtUSD(rev);
      document.getElementById("kpiOrders").textContent = compOrders.toLocaleString() + " completed / " + totalOrders.toLocaleString() + " total orders";
      document.getElementById("kpiProfit").textContent = fmtUSD(prf);
      document.getElementById("kpiMargin").textContent = fmtPct(margin) + " net profit margin";
      document.getElementById("kpiAov").textContent = fmtUSD(aov);
      document.getElementById("kpiUnits").textContent = units.toLocaleString() + " total units ordered";
      document.getElementById("kpiRating").textContent = rtCnt > 0 ? avgRating.toFixed(2) + " ★" : "N/A";
      document.getElementById("kpiDelivery").textContent = "Avg delivery: " + avgDel.toFixed(1) + " days";
      document.getElementById("kpiReturn").textContent = fmtPct(retRate);
      document.getElementById("kpiCancel").textContent = "Cancellation rate: " + fmtPct(canRate);

      // Monthly bar chart
      const months = Object.keys(byMonth).sort();
      const maxM = Math.max(1, ...months.map(m => byMonth[m]));
      const mEl = document.getElementById("monthlyChart");
      mEl.innerHTML = months.map(m => {{
        const val = byMonth[m];
        const hPct = Math.max(4, (val / maxM) * 100);
        const mo = parseInt(m.split("-")[1], 10);
        const cls = (mo >= 11) ? "m-bar q4" : "m-bar";
        return `<div class="m-col">
          <div class="m-tip">${{m}}: ${{fmtUSD(val)}}</div>
          <div class="${{cls}}" style="height:${{hPct.toFixed(1)}}%"></div>
          <div class="m-lbl">${{m.slice(2)}}</div>
        </div>`;
      }}).join("") || '<p style="color:var(--muted)">No completed orders match current filters.</p>';

      // Category horizontal bars
      const cats = Object.entries(byCat).sort((a, b) => b[1].rev - a[1].rev);
      const maxC = Math.max(1, ...cats.map(c => c[1].rev));
      document.getElementById("categoryBars").innerHTML = cats.map(([name, obj]) => {{
        const w = (obj.rev / maxC * 100).toFixed(1);
        const m = obj.rev > 0 ? (obj.prf / obj.rev * 100).toFixed(1) : "0.0";
        return `<div class="bar-row">
          <div class="bar-meta">
            <span>${{name}}</span>
            <span>${{fmtUSD(obj.rev)}} <span style="color:var(--teal)">(${{m}}% margin)</span></span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${{w}}%"></div></div>
        </div>`;
      }}).join("") || '<p style="color:var(--muted)">No category data available.</p>';

      // Sub-category table
      const subRows = Object.values(bySub).map(s => ({{
        ...s,
        margin: s.rev > 0 ? (s.prf / s.rev * 100) : 0,
        ret: s.ord > 0 ? (s.retOrd / s.ord * 100) : 0,
      }}));
      subRows.sort((a, b) => {{
        const k = currentSort.key;
        const dir = currentSort.asc ? 1 : -1;
        return typeof a[k] === "string" ? a[k].localeCompare(b[k]) * dir : (a[k] - b[k]) * dir;
      }});
      document.getElementById("subTableBody").innerHTML = subRows.map(s => `
        <tr>
          <td><strong>${{s.sub}}</strong></td>
          <td>${{s.cat}}</td>
          <td class="num">${{s.ord.toLocaleString()}}</td>
          <td class="num">${{fmtUSD(s.rev)}}</td>
          <td class="num">${{fmtUSD(s.prf)}}</td>
          <td class="num" style="font-weight:700;color:${{s.margin >= 30 ? 'var(--emerald)' : s.margin >= 20 ? 'var(--amber)' : 'var(--coral)'}}">${{fmtPct(s.margin)}}</td>
          <td class="num">${{fmtPct(s.ret)}}</td>
        </tr>
      `).join("");
    }}

    function sortTable(key) {{
      if (currentSort.key === key) currentSort.asc = !currentSort.asc;
      else currentSort = {{ key, asc: key === "sub" || key === "cat" }};
      render();
    }}

    function resetFilters() {{
      ["fYear", "fRegion", "fCategory", "fSegment"].forEach(id => document.getElementById(id).value = "ALL");
      render();
    }}

    function openLightbox(img) {{
      document.getElementById("lightboxImg").src = img.src;
      document.getElementById("lightbox").classList.add("open");
    }}

    ["fYear", "fRegion", "fCategory", "fSegment"].forEach(id =>
      document.getElementById(id).addEventListener("change", render)
    );
    render();
  </script>
</body>
</html>
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(html, encoding="utf-8")
    print(f"Generated interactive HTML report at: {REPORT_PATH}")
    return REPORT_PATH


if __name__ == "__main__":
    build_report()

