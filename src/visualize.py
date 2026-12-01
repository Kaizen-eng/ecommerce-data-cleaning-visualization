"""
Publication-Quality Matplotlib & Seaborn Visualization Suite and Executive KPI Dashboard.

Generates 6 visual storytelling figures in `outputs/charts/`:
  01_data_quality_before_after.png  - Missing values & remediation audit summary
  02_revenue_trend_seasonality.png  - 24-month revenue/profit trajectory & YoY comparison
  03_category_region_performance.png - Category revenue vs. margin & Region x Category heatmap
  04_discount_profit_outliers.png   - Outlier treatment, Discount Margin Trap, & Delivery Delay impact
  05_customer_segment_rfm.png       - Customer segment economics & Pareto revenue concentration
  06_executive_kpi_dashboard.png    - Multi-panel Executive KPI Dashboard (high-res poster layout)
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "ecommerce_sales_raw.csv"
CLEANED_DATA_PATH = ROOT_DIR / "data" / "cleaned" / "ecommerce_sales_cleaned.csv"
AUDIT_PATH = ROOT_DIR / "outputs" / "cleaning_audit_summary.json"
CHARTS_DIR = ROOT_DIR / "outputs" / "charts"

# Cohesive modern executive color palette
PALETTE = {
    "navy": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "light_bg": "#F8FAFC",
    "border": "#E2E8F0",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#DC2626",
    "purple": "#7C3AED",
    "emerald": "#059669",
    "sky": "#0284C7",
}

CAT_COLORS = ["#2563EB", "#0D9488", "#7C3AED", "#D97706", "#DC2626"]


def _configure_theme() -> None:
    """Apply clean, modern styling globally across Matplotlib and Seaborn."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": PALETTE["border"],
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": PALETTE["border"],
    })


def _fmt_currency_k(x: float, _pos=None) -> str:
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"${x / 1_000:.0f}K"
    return f"${x:.0f}"


def plot_data_quality_audit(audit: dict) -> Path:
    """Chart 01: Before vs. After Missing Values & Cleaning Actions Summary."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Data Quality Transformation: Raw Ingestion vs. Cleaned Dataset",
        fontsize=15.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.98,
    )

    # Panel 1: Missing Values Before vs After
    raw_miss = pd.Series(audit["raw_missing_by_column"])
    raw_miss = raw_miss[raw_miss > 0].sort_values(ascending=True)
    clean_miss_map = audit["cleaned_missing_by_column"]
    clean_miss = pd.Series([clean_miss_map.get(c, 0) for c in raw_miss.index], index=raw_miss.index)

    y = np.arange(len(raw_miss))
    h = 0.38
    bars_before = ax1.barh(y + h / 2, raw_miss.values, height=h, color=PALETTE["coral"], alpha=0.88, label="Before Cleaning (Raw)")
    bars_after = ax1.barh(y - h / 2, clean_miss.values, height=h, color=PALETTE["teal"], alpha=0.92, label="After Cleaning")

    ax1.set_yticks(y)
    ax1.set_yticklabels([c.replace("_", " ").title() for c in raw_miss.index])
    ax1.set_xlabel("Number of Missing / Null Values")
    ax1.set_title("Missing Values by Column (Before vs. After)", pad=12, color=PALETTE["slate"])
    ax1.legend(loc="lower right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    max_val = max(raw_miss.max(), 1)
    ax1.set_xlim(0, max_val * 1.24)
    for bar in bars_before:
        w = bar.get_width()
        ax1.text(w + max_val * 0.015, bar.get_y() + bar.get_height() / 2, f"{int(w)}",
                 va="center", fontsize=8.5, color=PALETTE["coral"], fontweight="bold")
    for bar in bars_after:
        w = bar.get_width()
        if w > 0:
            ax1.text(w + max_val * 0.015, bar.get_y() + bar.get_height() / 2, f"{int(w)} (kept*)",
                     va="center", fontsize=8.5, color=PALETTE["teal"], fontweight="bold")

    ax1.text(
        0.02, -0.15,
        "*Note: Legitimate unrated orders in Customer Rating are intentionally preserved as NaN with an `is_rated` flag.",
        transform=ax1.transAxes, fontsize=8.5, style="italic", color=PALETTE["muted"],
    )

    # Panel 2: Remediation Action Breakdown
    actions = audit["cleaning_actions"]
    outliers = audit["outliers_handled"]
    cat_total = sum(actions["categorical_values_standardized"].values())
    outlier_total = (
        outliers["discount_whole_pct_converted"]
        + outliers["discount_invalid_values_nullified"]
        + outliers["unit_price_negative_nullified"]
        + outliers["unit_price_iqr_outliers_nullified"]
        + outliers["quantity_non_positive_nullified"]
        + outliers["quantity_extreme_outliers_nullified"]
        + outliers["shipping_cost_outliers_nullified"]
        + outliers["delivery_days_non_positive_nullified"]
        + outliers["delivery_days_extreme_outliers_nullified"]
        + outliers["customer_rating_out_of_range_nullified"]
    )
    remediation = pd.Series({
        "Categorical Labels Standardized": cat_total,
        "Currency Price Strings Parsed": actions["currency_price_strings_parsed"],
        "Outliers & Invalid Values Treated": outlier_total,
        "Exact Duplicate Rows Removed": actions["exact_duplicates_removed"],
        "Partial Order ID Dups Resolved": actions["partial_order_id_duplicates_removed"],
        "Unrecoverable Date Rows Dropped": actions["rows_dropped_missing_or_invalid_date"],
    }).sort_values(ascending=True)

    colors_r = [PALETTE["muted"], PALETTE["amber"], PALETTE["coral"], PALETTE["purple"], PALETTE["sky"], PALETTE["blue"]]
    bars_r = ax2.barh(remediation.index, remediation.values, color=colors_r, height=0.58)
    ax2.set_xlabel("Records / Values Remediated")
    ax2.set_title("Data Preprocessing & Hygiene Actions", pad=12, color=PALETTE["slate"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlim(0, remediation.max() * 1.18)

    for bar in bars_r:
        w = bar.get_width()
        ax2.text(w + remediation.max() * 0.018, bar.get_y() + bar.get_height() / 2, f"{int(w):,}",
                 va="center", fontsize=9.5, fontweight="bold", color=PALETTE["navy"])

    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = CHARTS_DIR / "01_data_quality_before_after.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_revenue_trend_seasonality(df: pd.DataFrame, audit: dict) -> Path:
    """Chart 02: Monthly Revenue & Profit Trend + YoY Seasonality Comparison."""
    completed = df[df["order_status"] == "Completed"].copy()
    monthly = (
        completed.groupby("year_month", as_index=False)
        .agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "count"))
        .sort_values("year_month")
    )
    monthly["rev_3m_ma"] = monthly["revenue"].rolling(3, min_periods=1).mean()
    x = np.arange(len(monthly))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.5, 9.2), gridspec_kw={"height_ratios": [1.25, 1.0]})
    fig.suptitle(
        "Revenue Trajectory & Holiday Seasonality (2024–2025)",
        fontsize=15.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.98,
    )

    # Shaded Q4 Holiday windows
    for q4_start, q4_end, label in [(9.5, 11.5, "Q4 Holiday Peak"), (21.5, 23.5, None)]:
        if q4_end <= len(monthly):
            ax1.axvspan(q4_start, q4_end, color=PALETTE["amber"], alpha=0.11, label=label)

    ax1.fill_between(x, monthly["revenue"], alpha=0.14, color=PALETTE["blue"])
    ax1.plot(x, monthly["revenue"], marker="o", linewidth=2.4, color=PALETTE["blue"], label="Monthly Realized Revenue")
    ax1.plot(x, monthly["rev_3m_ma"], linestyle="--", linewidth=1.8, color=PALETTE["navy"], alpha=0.75, label="3-Month Moving Avg")
    ax1.plot(x, monthly["profit"], marker="s", markersize=5, linewidth=2.0, color=PALETTE["teal"], label="Monthly Realized Profit")

    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly["year_month"], rotation=45, ha="right")
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(_fmt_currency_k))
    ax1.set_ylabel("USD ($)")
    ax1.set_title("Monthly Realized Revenue & Profit with Q4 Holiday Peaks", pad=10, color=PALETTE["slate"])
    ax1.legend(loc="upper left", ncol=2, fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Annotate peak month
    peak_idx = int(monthly["revenue"].idxmax())
    peak_pos = list(monthly.index).index(peak_idx)
    peak_val = monthly.loc[peak_idx, "revenue"]
    peak_lbl = monthly.loc[peak_idx, "year_month"]
    ax1.set_ylim(0, peak_val * 1.18)
    ax1.annotate(
        f"Peak: {peak_lbl}\n${peak_val:,.0f}",
        xy=(peak_pos, peak_val),
        xytext=(max(0, peak_pos - 4.8), peak_val * 0.90),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.2),
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor=PALETTE["amber"]),
    )

    # YoY Callout badge (placed in open upper-center space)
    yoy = audit["executive_kpis"]["yoy_revenue_growth_pct"]
    ax1.text(
        0.52, 0.90,
        f"YoY Revenue Growth (2024 → 2025): +{yoy:.1f}%",
        transform=ax1.transAxes, ha="center", fontsize=10, fontweight="bold",
        color=PALETTE["emerald"],
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ECFDF5", edgecolor=PALETTE["emerald"]),
    )

    # Bottom Panel: YoY Monthly Side-by-Side Comparison
    yoy_tbl = (
        completed.groupby(["order_month", "order_year"], as_index=False)["net_revenue"]
        .sum()
        .pivot(index="order_month", columns="order_year", values="net_revenue")
        .fillna(0)
    )
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    m_idx = np.arange(12)
    w = 0.37
    if 2024 in yoy_tbl.columns:
        ax2.bar(m_idx - w / 2, yoy_tbl[2024].values, width=w, color="#94A3B8", label="2024 Revenue")
    if 2025 in yoy_tbl.columns:
        ax2.bar(m_idx + w / 2, yoy_tbl[2025].values, width=w, color=PALETTE["blue"], label="2025 Revenue")

    ax2.set_xticks(m_idx)
    ax2.set_xticklabels(months)
    ax2.yaxis.set_major_formatter(mtick.FuncFormatter(_fmt_currency_k))
    ax2.set_ylabel("Realized Revenue ($)")
    ax2.set_title("Year-over-Year Monthly Comparison: Consistent Expansion Across All Quarters", pad=10, color=PALETTE["slate"])
    ax2.legend(loc="upper left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = CHARTS_DIR / "02_revenue_trend_seasonality.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_category_region_performance(df: pd.DataFrame) -> Path:
    """Chart 03: Category Revenue vs. Profit Margin & Region x Category Heatmap."""
    completed = df[df["order_status"] == "Completed"].copy()

    cat_summary = (
        completed.groupby("category", as_index=False)
        .agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "count"))
    )
    cat_summary["margin_pct"] = (cat_summary["profit"] / cat_summary["revenue"] * 100.0).round(1)
    cat_summary = cat_summary.sort_values("revenue", ascending=True)

    fig = plt.figure(figsize=(16, 6.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.1, 0.85, 1.35], wspace=0.34)
    fig.suptitle(
        "Category Economics & Regional Revenue Footprint",
        fontsize=15.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )

    # Panel A: Realized Revenue by Category
    ax1 = fig.add_subplot(gs[0])
    bars1 = ax1.barh(cat_summary["category"], cat_summary["revenue"], color=CAT_COLORS[: len(cat_summary)], height=0.58)
    ax1.xaxis.set_major_formatter(mtick.FuncFormatter(_fmt_currency_k))
    ax1.set_title("Realized Revenue by Category", color=PALETTE["slate"], pad=10)
    ax1.set_xlabel("Realized Revenue ($)")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlim(0, cat_summary["revenue"].max() * 1.24)
    for b in bars1:
        w = b.get_width()
        ax1.text(w + cat_summary["revenue"].max() * 0.02, b.get_y() + b.get_height() / 2,
                 f"${w / 1000:.1f}K", va="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])

    # Panel B: Profit Margin (%) by Category
    ax2 = fig.add_subplot(gs[1])
    margin_colors = [PALETTE["emerald"] if m >= 32 else PALETTE["amber"] if m >= 22 else PALETTE["coral"]
                     for m in cat_summary["margin_pct"]]
    bars2 = ax2.barh(cat_summary["category"], cat_summary["margin_pct"], color=margin_colors, height=0.58)
    ax2.set_yticks([])
    ax2.set_title("Net Profit Margin (%)", color=PALETTE["slate"], pad=10)
    ax2.set_xlabel("Profit Margin (%)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlim(0, cat_summary["margin_pct"].max() * 1.28)
    for b in bars2:
        w = b.get_width()
        ax2.text(w + 1.0, b.get_y() + b.get_height() / 2, f"{w:.1f}%",
                 va="center", fontsize=9.5, fontweight="bold", color=PALETTE["navy"])

    # Panel C: Region x Category Revenue Heatmap ($K)
    ax3 = fig.add_subplot(gs[2])
    piv = (
        completed.pivot_table(index="category", columns="region", values="net_revenue", aggfunc="sum", fill_value=0)
        / 1000.0
    )
    piv = piv.loc[cat_summary["category"][::-1]]
    sns.heatmap(
        piv,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Realized Revenue ($K)"},
        ax=ax3,
    )
    ax3.set_title("Revenue Heatmap ($K): Category × Region", color=PALETTE["slate"], pad=10)
    ax3.set_xlabel("")
    ax3.set_ylabel("")
    ax3.tick_params(axis="x", rotation=20)

    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.11, right=0.97)
    out = CHARTS_DIR / "03_category_region_performance.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_discount_delivery_outliers(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> Path:
    """Chart 04: Outlier Remediation, Discount Margin Trap, & Delivery Delay Cliff."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.suptitle(
        "Outlier Remediation & Operational Drivers of Margin Erosion and Returns",
        fontsize=15.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.98,
    )

    # Panel A: Delivery Days Outlier Remediation (Before vs After)
    ax = axes[0, 0]
    raw_del = pd.to_numeric(df_raw["delivery_days"], errors="coerce").dropna()
    clean_del = df_clean["delivery_days"].dropna()
    box_df = pd.DataFrame({
        "Delivery Days": np.concatenate([raw_del.values, clean_del.values]),
        "Stage": ["Raw (With Outliers)"] * len(raw_del) + ["Cleaned (IQR Treated)"] * len(clean_del),
    })
    sns.boxplot(
        data=box_df, x="Stage", y="Delivery Days", hue="Stage",
        palette={"Raw (With Outliers)": PALETTE["coral"], "Cleaned (IQR Treated)": PALETTE["teal"]},
        width=0.48, fliersize=4.5, legend=False, ax=ax,
    )
    ax.axhline(0, color=PALETTE["muted"], linestyle=":", linewidth=1)
    ax.set_title("Outlier Treatment: Delivery Days (Before vs. After)", color=PALETTE["slate"], pad=10)
    ax.set_xlabel("")
    ax.set_ylabel("Delivery Days")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.annotate(
        f"Raw max: {raw_del.max():.0f}d | min: {raw_del.min():.0f}d\nCleaned range: {clean_del.min():.0f}d–{clean_del.max():.0f}d",
        xy=(0.50, 0.82), xycoords="axes fraction", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["light_bg"], edgecolor=PALETTE["border"]),
    )

    # Panel B: The Discount Margin Trap
    ax = axes[0, 1]
    tier_order = ["No Discount (0%)", "Low (1-15%)", "Moderate (16-25%)", "Deep (>25%)"]
    disc_stats = (
        df_clean.groupby("discount_tier", as_index=False)
        .agg(
            avg_margin=("profit_margin_pct", "mean"),
            return_rate=("order_status", lambda s: (s == "Returned").mean() * 100.0),
            orders=("order_id", "count"),
        )
    )
    disc_stats["discount_tier"] = pd.Categorical(disc_stats["discount_tier"], categories=tier_order, ordered=True)
    disc_stats = disc_stats.sort_values("discount_tier")

    x = np.arange(len(disc_stats))
    bar_colors = [PALETTE["emerald"], PALETTE["teal"], PALETTE["amber"], PALETTE["coral"]]
    bars = ax.bar(x, disc_stats["avg_margin"], width=0.52, color=bar_colors, alpha=0.9, label="Avg Profit Margin (%)")
    ax.axhline(0, color=PALETTE["navy"], linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(disc_stats["discount_tier"], rotation=10)
    ax.set_ylabel("Avg Profit Margin (%)", color=PALETTE["navy"])
    ax.set_ylim(min(-5, disc_stats["avg_margin"].min() - 6), disc_stats["avg_margin"].max() + 10)
    ax.set_title("The Discount Margin Trap: Margin Collapse vs. Return Spike", color=PALETTE["slate"], pad=10)
    ax.spines["top"].set_visible(False)

    for b in bars:
        h = b.get_height()
        offset = 1.2 if h >= 0 else -3.2
        ax.text(b.get_x() + b.get_width() / 2, h + offset, f"{h:.1f}%",
                ha="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])

    ax_r = ax.twinx()
    ax_r.plot(x, disc_stats["return_rate"], color=PALETTE["navy"], marker="D", linewidth=2.2,
              markersize=6.5, label="Return Rate (%)")
    ax_r.set_ylabel("Return Rate (%)", color=PALETTE["navy"])
    ax_r.set_ylim(0, disc_stats["return_rate"].max() * 1.45)
    ax_r.grid(False)
    ax_r.spines["top"].set_visible(False)
    for xi, rr in zip(x, disc_stats["return_rate"]):
        ax_r.text(xi, rr + 0.8, f"{rr:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    # Panel C: Delivery Speed Tier vs. Customer Rating
    ax = axes[1, 0]
    speed_order = ["Fast (1-4d)", "Standard (5-8d)", "Delayed (9+d)"]
    rated = df_clean[df_clean["is_rated"]].copy()
    sns.violinplot(
        data=rated, x="delivery_speed_tier", y="customer_rating", hue="delivery_speed_tier",
        order=speed_order,
        palette={"Fast (1-4d)": PALETTE["emerald"], "Standard (5-8d)": PALETTE["sky"], "Delayed (9+d)": PALETTE["coral"]},
        inner="quartile", legend=False, alpha=0.82, ax=ax,
    )
    means = rated.groupby("delivery_speed_tier")["customer_rating"].mean().reindex(speed_order)
    for idx_m, m_val in enumerate(means):
        ax.scatter(idx_m, m_val, color="white", edgecolor=PALETTE["navy"], s=65, zorder=5, linewidth=1.5)
        ax.text(idx_m + 0.14, m_val, f"Mean: {m_val:.2f}★", va="center", fontsize=9,
                fontweight="bold", color=PALETTE["navy"],
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=PALETTE["border"], alpha=0.9))

    ax.set_title("Delivery Delay Cliff: Customer Rating by Delivery Speed", color=PALETTE["slate"], pad=10)
    ax.set_xlabel("Delivery Speed Tier")
    ax.set_ylabel("Customer Rating (1.0 – 5.0)")
    ax.set_ylim(0.7, 5.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: Regional Delivery Speed vs. Return Rate
    ax = axes[1, 1]
    reg_ops = (
        df_clean.groupby("region", as_index=False)
        .agg(
            avg_delivery=("delivery_days", "mean"),
            return_rate=("order_status", lambda s: (s == "Returned").mean() * 100.0),
            avg_rating=("customer_rating", "mean"),
            orders=("order_id", "count"),
        )
        .sort_values("avg_delivery", ascending=True)
    )
    x_reg = np.arange(len(reg_ops))
    w = 0.36
    b1 = ax.bar(x_reg - w / 2, reg_ops["avg_delivery"], width=w, color=PALETTE["sky"], label="Avg Delivery Days")
    b2 = ax.bar(x_reg + w / 2, reg_ops["return_rate"], width=w, color=PALETTE["coral"], label="Return Rate (%)")
    ax.set_xticks(x_reg)
    ax.set_xticklabels(reg_ops["region"], rotation=10)
    ax.set_ylabel("Days / Percentage (%)")
    ax.set_title("Regional Bottlenecks: Slower Shipping Drives Higher Returns", color=PALETTE["slate"], pad=10)
    ax.legend(loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(reg_ops["avg_delivery"].max(), reg_ops["return_rate"].max()) * 1.25)

    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}d",
                ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["sky"])
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}%",
                ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["coral"])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = CHARTS_DIR / "04_discount_profit_outliers.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_customer_segment_pareto(df: pd.DataFrame) -> Path:
    """Chart 05: Customer Segment Economics & Pareto Revenue Concentration."""
    completed = df[df["order_status"] == "Completed"].copy()

    seg_stats = (
        df.groupby("customer_segment", as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            return_rate=("order_status", lambda s: (s == "Returned").mean() * 100.0),
            realized_rev=("realized_revenue", "sum"),
        )
    )
    aov_by_seg = completed.groupby("customer_segment")["net_revenue"].mean().rename("aov")
    seg_stats = seg_stats.merge(aov_by_seg, on="customer_segment").sort_values("aov", ascending=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.0))
    fig.suptitle(
        "Customer Segment Value & Revenue Concentration (Pareto Analysis)",
        fontsize=15.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.98,
    )

    # Panel 1: AOV & Return Rate by Customer Segment
    x = np.arange(len(seg_stats))
    seg_colors = [PALETTE["blue"], PALETTE["purple"], PALETTE["teal"]]
    bars = ax1.bar(x, seg_stats["aov"], width=0.48, color=seg_colors, alpha=0.9, label="Average Order Value ($)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(seg_stats["customer_segment"], fontweight="bold")
    ax1.set_ylabel("Average Order Value ($)")
    ax1.set_ylim(0, seg_stats["aov"].max() * 1.25)
    ax1.set_title("Segment Economics: Corporate Leads AOV with Lowest Returns", color=PALETTE["slate"], pad=12)
    ax1.spines["top"].set_visible(False)

    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 18, f"${b.get_height():,.0f}",
                 ha="center", fontsize=10, fontweight="bold", color=PALETTE["navy"])

    ax1_r = ax1.twinx()
    ax1_r.plot(x, seg_stats["return_rate"], color=PALETTE["coral"], marker="o", linewidth=2.3,
               markersize=7.5, label="Return Rate (%)")
    ax1_r.set_ylabel("Return Rate (%)", color=PALETTE["coral"])
    ax1_r.set_ylim(0, seg_stats["return_rate"].max() * 1.85)
    ax1_r.grid(False)
    ax1_r.spines["top"].set_visible(False)
    for xi, rr in zip(x, seg_stats["return_rate"]):
        ax1_r.text(
            xi, rr - 0.95, f"{rr:.1f}%", ha="center", fontsize=9, fontweight="bold",
            color=PALETTE["coral"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["coral"], alpha=0.92),
        )

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=9)

    # Panel 2: Pareto / Cumulative Revenue Concentration Curve
    cust_rev = (
        completed.groupby("customer_id")["net_revenue"]
        .sum()
        .sort_values(ascending=False)
        .reset_index(drop=True)
    )
    cum_cust_pct = np.arange(1, len(cust_rev) + 1) / len(cust_rev) * 100.0
    cum_rev_pct = cust_rev.cumsum() / cust_rev.sum() * 100.0

    # Find revenue share at top 20% customers (exact slice matching report)
    top_20_n = max(1, int(len(cust_rev) * 0.20))
    rev_at_20 = float(cust_rev.iloc[:top_20_n].sum() / cust_rev.sum() * 100.0)

    ax2.plot(cum_cust_pct, cum_rev_pct, color=PALETTE["blue"], linewidth=2.6, label="Cumulative Revenue Share")
    ax2.fill_between(cum_cust_pct, cum_rev_pct, cum_cust_pct, color=PALETTE["blue"], alpha=0.10)
    ax2.plot([0, 100], [0, 100], linestyle="--", color=PALETTE["muted"], linewidth=1.3, label="Equal Distribution Line")
    ax2.scatter([20.0], [rev_at_20], color=PALETTE["coral"], s=80, zorder=5)
    ax2.axvline(20.0, color=PALETTE["coral"], linestyle=":", linewidth=1.2)
    ax2.axhline(rev_at_20, color=PALETTE["coral"], linestyle=":", linewidth=1.2)

    ax2.annotate(
        f"Top 20% of Customers\nGenerate {rev_at_20:.1f}% of Revenue",
        xy=(20.0, rev_at_20),
        xytext=(34.0, rev_at_20 - 16.0),
        arrowprops=dict(arrowstyle="->", color=PALETTE["coral"], lw=1.4),
        fontsize=10,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor=PALETTE["coral"]),
    )

    ax2.set_xlabel("Cumulative % of Customers (Ranked by Spend)")
    ax2.set_ylabel("Cumulative % of Realized Revenue")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 103)
    ax2.set_title("Customer Revenue Concentration Curve", color=PALETTE["slate"], pad=12)
    ax2.legend(loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = CHARTS_DIR / "05_customer_segment_rfm.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_executive_dashboard(df: pd.DataFrame, audit: dict) -> Path:
    """Chart 06: Multi-panel Executive KPI Dashboard (16x10 poster layout)."""
    kpis = audit["executive_kpis"]
    completed = df[df["order_status"] == "Completed"].copy()

    fig = plt.figure(figsize=(18, 11.2), facecolor="#F8FAFC")
    gs = gridspec.GridSpec(3, 4, height_ratios=[0.78, 1.55, 1.55], hspace=0.42, wspace=0.30)

    # Top Title Banner
    fig.text(
        0.03, 0.955,
        "E-COMMERCE SALES & OPERATIONS — EXECUTIVE KPI DASHBOARD (2024–2025)",
        fontsize=17, fontweight="bold", color=PALETTE["navy"],
    )
    fig.text(
        0.03, 0.928,
        f"Cleaned Dataset: {audit['cleaned_shape']['rows']:,} Verified Orders | "
        f"{kpis['unique_customers']:,} Customers | "
        f"{audit['cleaning_actions']['exact_duplicates_removed'] + audit['cleaning_actions']['partial_order_id_duplicates_removed']} Duplicates Removed",
        fontsize=10.5, color=PALETTE["muted"],
    )

    # Row 0: 4 Executive KPI Cards
    kpi_cards = [
        ("REALIZED REVENUE", f"${kpis['realized_revenue'] / 1e6:.2f}M", f"+{kpis['yoy_revenue_growth_pct']:.1f}% YoY (2024→2025)", PALETTE["blue"]),
        ("REALIZED PROFIT", f"${kpis['realized_profit'] / 1e3:.1f}K", f"{kpis['overall_profit_margin_pct']:.1f}% Net Profit Margin", PALETTE["emerald"]),
        ("AVG ORDER VALUE", f"${kpis['average_order_value']:,.2f}", f"{kpis['completed_orders']:,} Completed Orders", PALETTE["purple"]),
        ("CUSTOMER HEALTH", f"{kpis['avg_customer_rating']:.2f} / 5.0 ★", f"Return Rate: {kpis['return_rate_pct']:.1f}% | Avg {kpis['avg_delivery_days']:.1f}d Ship", PALETTE["amber"]),
    ]
    for i, (title, main_val, sub, accent) in enumerate(kpi_cards):
        ax_k = fig.add_subplot(gs[0, i])
        ax_k.set_facecolor("white")
        ax_k.set_xticks([])
        ax_k.set_yticks([])
        for spine in ax_k.spines.values():
            spine.set_edgecolor(PALETTE["border"])
            spine.set_linewidth(1.1)
        # Left accent bar
        ax_k.axvspan(0, 0.035, color=accent, ymin=0, ymax=1)
        ax_k.set_xlim(0, 1)
        ax_k.set_ylim(0, 1)
        ax_k.text(0.09, 0.76, title, fontsize=9, fontweight="bold", color=PALETTE["muted"])
        ax_k.text(0.09, 0.40, main_val, fontsize=19, fontweight="bold", color=PALETTE["navy"])
        ax_k.text(0.09, 0.14, sub, fontsize=9, fontweight="bold", color=accent)

    # Row 1, Cols 0-1: Monthly Revenue & Profit Trend
    ax_trend = fig.add_subplot(gs[1, 0:2])
    ax_trend.set_facecolor("white")
    monthly = (
        completed.groupby("year_month", as_index=False)
        .agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"))
        .sort_values("year_month")
    )
    xm = np.arange(len(monthly))
    ax_trend.fill_between(xm, monthly["revenue"], color=PALETTE["blue"], alpha=0.12)
    ax_trend.plot(xm, monthly["revenue"], marker="o", markersize=4, lw=2.2, color=PALETTE["blue"], label="Revenue")
    ax_trend.plot(xm, monthly["profit"], marker="s", markersize=3.5, lw=1.8, color=PALETTE["teal"], label="Profit")
    ax_trend.set_xticks(xm[::3])
    ax_trend.set_xticklabels(monthly["year_month"].iloc[::3], rotation=25, ha="right", fontsize=8.5)
    ax_trend.yaxis.set_major_formatter(mtick.FuncFormatter(_fmt_currency_k))
    ax_trend.set_title("Monthly Revenue & Profit Trajectory (Q4 Holiday Surges)", fontsize=11.5, color=PALETTE["navy"], pad=8)
    ax_trend.legend(loc="upper left", fontsize=8.5)
    ax_trend.spines["top"].set_visible(False)
    ax_trend.spines["right"].set_visible(False)

    # Row 1, Cols 2-3: Category Revenue vs Margin Scatter/Bar
    ax_cat = fig.add_subplot(gs[1, 2:4])
    ax_cat.set_facecolor("white")
    cat_df = (
        completed.groupby("category", as_index=False)
        .agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"))
    )
    cat_df["margin"] = cat_df["profit"] / cat_df["revenue"] * 100.0
    cat_df = cat_df.sort_values("revenue", ascending=True)
    yc = np.arange(len(cat_df))
    bars_c = ax_cat.barh(yc, cat_df["revenue"], color=CAT_COLORS[: len(cat_df)], height=0.55)
    ax_cat.set_yticks(yc)
    ax_cat.set_yticklabels(cat_df["category"], fontsize=9.5)
    ax_cat.xaxis.set_major_formatter(mtick.FuncFormatter(_fmt_currency_k))
    ax_cat.set_xlim(0, cat_df["revenue"].max() * 1.32)
    ax_cat.set_title("Category Revenue ($K) & Profit Margin (%)", fontsize=11.5, color=PALETTE["navy"], pad=8)
    ax_cat.spines["top"].set_visible(False)
    ax_cat.spines["right"].set_visible(False)
    for b, m in zip(bars_c, cat_df["margin"]):
        w = b.get_width()
        ax_cat.text(w + cat_df["revenue"].max() * 0.02, b.get_y() + b.get_height() / 2,
                    f"${w / 1e3:.0f}K ({m:.1f}% margin)", va="center", fontsize=8.5,
                    fontweight="bold", color=PALETTE["navy"])

    # Row 2, Cols 0-1: Discount Margin Trap
    ax_disc = fig.add_subplot(gs[2, 0:2])
    ax_disc.set_facecolor("white")
    tier_order = ["No Discount (0%)", "Low (1-15%)", "Moderate (16-25%)", "Deep (>25%)"]
    d_df = (
        df.groupby("discount_tier", as_index=False)
        .agg(margin=("profit_margin_pct", "mean"), returns=("order_status", lambda s: (s == "Returned").mean() * 100.0))
    )
    d_df["discount_tier"] = pd.Categorical(d_df["discount_tier"], categories=tier_order, ordered=True)
    d_df = d_df.sort_values("discount_tier")
    xd = np.arange(len(d_df))
    b_d = ax_disc.bar(xd, d_df["margin"], width=0.50,
                      color=[PALETTE["emerald"], PALETTE["teal"], PALETTE["amber"], PALETTE["coral"]],
                      label="Avg Margin (%)")
    ax_disc.axhline(0, color=PALETTE["navy"], lw=0.8)
    ax_disc.set_xticks(xd)
    ax_disc.set_xticklabels(d_df["discount_tier"], fontsize=8.8)
    ax_disc.set_ylabel("Avg Profit Margin (%)")
    ax_disc.set_ylim(min(-4, d_df["margin"].min() - 5), d_df["margin"].max() + 10)
    ax_disc.set_title("Discount Margin Trap: Deep Discounts (>25%) Crush Margins", fontsize=11.5, color=PALETTE["navy"], pad=8)
    ax_disc.spines["top"].set_visible(False)
    for b in b_d:
        h = b.get_height()
        ax_disc.text(b.get_x() + b.get_width() / 2, h + (1.2 if h >= 0 else -2.8),
                     f"{h:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["navy"])
    ax_dr = ax_disc.twinx()
    ax_dr.plot(xd, d_df["returns"], color=PALETTE["navy"], marker="D", lw=2, label="Return Rate (%)")
    ax_dr.set_ylabel("Return Rate (%)")
    ax_dr.set_ylim(0, d_df["returns"].max() * 1.45)
    ax_dr.grid(False)
    ax_dr.spines["top"].set_visible(False)
    l1, lb1 = ax_disc.get_legend_handles_labels()
    l2, lb2 = ax_dr.get_legend_handles_labels()
    ax_disc.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.2)

    # Row 2, Cols 2-3: Delivery Speed vs Rating & Returns
    ax_del = fig.add_subplot(gs[2, 2:4])
    ax_del.set_facecolor("white")
    speed_order = ["Fast (1-4d)", "Standard (5-8d)", "Delayed (9+d)"]
    del_df = (
        df.groupby("delivery_speed_tier", as_index=False)
        .agg(
            rating=("customer_rating", "mean"),
            returns=("order_status", lambda s: (s == "Returned").mean() * 100.0),
        )
    )
    del_df["delivery_speed_tier"] = pd.Categorical(del_df["delivery_speed_tier"], categories=speed_order, ordered=True)
    del_df = del_df.sort_values("delivery_speed_tier")
    xs = np.arange(len(del_df))
    b_r = ax_del.bar(xs - 0.18, del_df["rating"], width=0.35, color=PALETTE["teal"], label="Avg Rating (1–5★)")
    ax_del.set_xticks(xs)
    ax_del.set_xticklabels(del_df["delivery_speed_tier"], fontsize=9.5)
    ax_del.set_ylabel("Avg Customer Rating (★)", color=PALETTE["teal"])
    ax_del.set_ylim(0, 5.6)
    ax_del.set_title("Delivery Delay Impact: Rating Drop & Return Surge (9+ Days)", fontsize=11.5, color=PALETTE["navy"], pad=8)
    ax_del.spines["top"].set_visible(False)
    for b in b_r:
        ax_del.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{b.get_height():.2f}★",
                    ha="center", fontsize=9, fontweight="bold", color=PALETTE["teal"])

    ax_del_r = ax_del.twinx()
    b_ret = ax_del_r.bar(xs + 0.18, del_df["returns"], width=0.35, color=PALETTE["coral"], alpha=0.88, label="Return Rate (%)")
    ax_del_r.set_ylabel("Return Rate (%)", color=PALETTE["coral"])
    ax_del_r.set_ylim(0, del_df["returns"].max() * 1.38)
    ax_del_r.grid(False)
    ax_del_r.spines["top"].set_visible(False)
    for b in b_ret:
        ax_del_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%",
                      ha="center", fontsize=9, fontweight="bold", color=PALETTE["coral"])

    l1, lb1 = ax_del.get_legend_handles_labels()
    l2, lb2 = ax_del_r.get_legend_handles_labels()
    ax_del.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.2)

    fig.subplots_adjust(top=0.89, bottom=0.06, left=0.05, right=0.95)
    out = CHARTS_DIR / "06_executive_kpi_dashboard.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def main() -> None:
    _configure_theme()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(RAW_DATA_PATH, dtype={"unit_price": object, "order_date": object})
    df_clean = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["order_date"])
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        audit = json.load(f)

    generated = [
        plot_data_quality_audit(audit),
        plot_revenue_trend_seasonality(df_clean, audit),
        plot_category_region_performance(df_clean),
        plot_discount_delivery_outliers(df_raw, df_clean),
        plot_customer_segment_pareto(df_clean),
        plot_executive_dashboard(df_clean, audit),
    ]
    print("=== Visualization Suite Generated ===")
    for p in generated:
        print(f"  - {p.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()

