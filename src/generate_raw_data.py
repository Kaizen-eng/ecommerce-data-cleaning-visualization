"""
Generate a realistic raw E-Commerce Sales & Customer dataset with intentional
real-world data quality issues for cleaning, EDA, and visualization storytelling.

Embedded Data Quality Challenges:
  - Exact duplicate rows & partial duplicate order_ids
  - Mixed date formats (ISO, DD/MM/YYYY, 'Mon DD, YYYY', YYYY.MM.DD) + malformed/missing dates
  - Inconsistent categorical strings (casing, whitespace, abbreviations, typos)
  - Currency-formatted price strings ('$1,299.00'), negative values, and decimal-shift outliers
  - Quantity anomalies (zeros, negative values, extreme typo spikes)
  - Discount formatting errors (whole numbers like 15 instead of 0.15, negatives, >100%)
  - Out-of-range customer ratings & realistic missingness (~13% unrated orders)
  - Negative and extreme delivery day outliers

Embedded Business Patterns (for meaningful storytelling after cleaning):
  - ~20% YoY revenue growth (2024 -> 2025) with strong Q4 holiday surges
  - Discount Margin Trap: discounts >25% erode net profit margins and elevate returns
  - Delivery Delay Impact: delivery >8 days drops customer ratings & increases return rates
  - Category Trade-offs: Electronics leads revenue; Beauty & Health / Home & Kitchen lead margins
  - Customer Concentration: Corporate segment has higher AOV and lower return rates; Pareto effect
"""

from pathlib import Path
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "ecommerce_sales_raw.csv"


CATALOG = {
    "Electronics": {
        "sub_categories": {
            "Laptops": (780.0, 140.0, 0.24),
            "Smartphones": (540.0, 95.0, 0.26),
            "Headphones": (145.0, 35.0, 0.34),
            "Smartwatches": (230.0, 45.0, 0.31),
        },
        "weight": 0.27,
    },
    "Home & Kitchen": {
        "sub_categories": {
            "Coffee Makers": (135.0, 30.0, 0.42),
            "Air Purifiers": (210.0, 45.0, 0.40),
            "Cookware Sets": (165.0, 35.0, 0.44),
            "Smart Lighting": (85.0, 20.0, 0.46),
        },
        "weight": 0.22,
    },
    "Apparel": {
        "sub_categories": {
            "Running Shoes": (110.0, 22.0, 0.38),
            "Winter Jackets": (145.0, 30.0, 0.36),
            "Casual Wear": (58.0, 14.0, 0.41),
            "Athleisure": (72.0, 16.0, 0.43),
        },
        "weight": 0.21,
    },
    "Beauty & Health": {
        "sub_categories": {
            "Skincare Kits": (78.0, 18.0, 0.54),
            "Supplements": (48.0, 12.0, 0.56),
            "Grooming Devices": (92.0, 20.0, 0.48),
        },
        "weight": 0.16,
    },
    "Sports & Outdoors": {
        "sub_categories": {
            "Yoga & Fitness": (68.0, 16.0, 0.45),
            "Camping Gear": (155.0, 35.0, 0.40),
            "Cycling Accessories": (95.0, 22.0, 0.42),
        },
        "weight": 0.14,
    },
}

REGIONS = ["North America", "Europe", "Asia-Pacific", "Latin America"]
REGION_WEIGHTS = [0.38, 0.28, 0.22, 0.12]
REGION_DELIVERY_BASE = {
    "North America": (3.8, 1.4),
    "Europe": (4.6, 1.6),
    "Asia-Pacific": (6.2, 2.3),
    "Latin America": (7.8, 2.8),
}
REGION_SHIPPING_BASE = {
    "North America": 9.5,
    "Europe": 12.5,
    "Asia-Pacific": 15.0,
    "Latin America": 19.5,
}

SEGMENTS = ["Consumer", "Corporate", "Small Business"]
SEGMENT_WEIGHTS = [0.58, 0.24, 0.18]

PAYMENTS = ["Credit Card", "PayPal", "UPI / Digital Wallet", "Bank Transfer"]
PAYMENT_WEIGHTS = [0.46, 0.24, 0.20, 0.10]


def _format_messy_date(dt: pd.Timestamp, rng: np.random.Generator) -> str:
    """Randomly format a valid date into inconsistent real-world date strings."""
    roll = rng.random()
    if roll < 0.62:
        return dt.strftime("%Y-%m-%d")
    if roll < 0.78:
        return dt.strftime("%d/%m/%Y")
    if roll < 0.90:
        return dt.strftime("%b %d, %Y")
    return dt.strftime("%Y.%m.%d")


def _inject_categorical_noise(value: str, noise_map: dict[str, list[str]], rng: np.random.Generator, prob: float) -> str:
    """Introduce realistic casing, whitespace, and abbreviation inconsistencies."""
    if rng.random() < prob and value in noise_map:
        return str(rng.choice(noise_map[value]))
    return value


def generate_raw_ecommerce_dataset(n_clean_orders: int = 2450, seed: int = 42) -> pd.DataFrame:
    """Create a realistic raw E-Commerce dataset with controlled imperfections."""
    rng = np.random.default_rng(seed)

    # Customer pool with Pareto activity distribution (power-law weights)
    n_customers = 620
    customer_ids = [f"CUST-{i:04d}" for i in range(1, n_customers + 1)]
    customer_weights = rng.pareto(a=1.6, size=n_customers) + 0.35
    customer_weights /= customer_weights.sum()

    # Assign a consistent primary segment & region to each customer
    customer_segment_map = {
        cid: str(rng.choice(SEGMENTS, p=SEGMENT_WEIGHTS)) for cid in customer_ids
    }
    customer_region_map = {
        cid: str(rng.choice(REGIONS, p=REGION_WEIGHTS)) for cid in customer_ids
    }

    # Generate 24 months of dates (2024-01-01 to 2025-12-31) with YoY growth & Q4 seasonality
    all_dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    month_seasonality = {
        1: 0.82, 2: 0.78, 3: 0.90, 4: 0.94, 5: 0.98, 6: 1.00,
        7: 0.96, 8: 1.02, 9: 1.06, 10: 1.12, 11: 1.48, 12: 1.62,
    }
    date_weights = np.array([
        month_seasonality[d.month] * (1.20 if d.year == 2025 else 1.00)
        for d in all_dates
    ])
    date_weights /= date_weights.sum()
    sampled_dates = pd.to_datetime(rng.choice(all_dates, size=n_clean_orders, p=date_weights))
    sampled_dates = np.sort(sampled_dates)

    categories = list(CATALOG.keys())
    category_weights = [CATALOG[c]["weight"] for c in categories]

    rows = []
    for idx in range(n_clean_orders):
        order_id = f"ORD-{10001 + idx}"
        dt = pd.Timestamp(sampled_dates[idx])
        cid = str(rng.choice(customer_ids, p=customer_weights))
        segment = customer_segment_map[cid]
        region = customer_region_map[cid]

        # Q4 boosts Electronics and Home & Kitchen share slightly
        cat_probs = np.array(category_weights, dtype=float)
        if dt.month in (11, 12):
            cat_probs[0] *= 1.25  # Electronics
            cat_probs[1] *= 1.15  # Home & Kitchen
            cat_probs /= cat_probs.sum()
        category = str(rng.choice(categories, p=cat_probs))

        sub_cats = list(CATALOG[category]["sub_categories"].keys())
        sub_category = str(rng.choice(sub_cats))
        base_price, price_sd, base_margin = CATALOG[category]["sub_categories"][sub_category]

        unit_price = max(12.0, round(float(rng.normal(base_price, price_sd)), 2))
        unit_cost = round(unit_price * (1.0 - base_margin + float(rng.normal(0.0, 0.025))), 2)

        # Segment affects quantity (Corporate & Small Business buy more units per order)
        if segment == "Corporate":
            quantity = int(rng.choice([2, 3, 4, 5, 6, 8], p=[0.20, 0.24, 0.22, 0.16, 0.10, 0.08]))
        elif segment == "Small Business":
            quantity = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.18, 0.28, 0.24, 0.15, 0.09, 0.06]))
        else:
            quantity = int(rng.choice([1, 2, 3, 4], p=[0.54, 0.28, 0.12, 0.06]))

        # Discount patterns: heavier in Nov/Dec and in Apparel/Electronics
        if dt.month in (11, 12):
            discount_pct = float(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.35],
                                            p=[0.10, 0.10, 0.18, 0.22, 0.18, 0.14, 0.08]))
        elif category in ("Apparel", "Electronics"):
            discount_pct = float(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.35],
                                            p=[0.24, 0.16, 0.20, 0.16, 0.10, 0.09, 0.05]))
        else:
            discount_pct = float(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25],
                                            p=[0.38, 0.20, 0.18, 0.12, 0.08, 0.04]))

        # Shipping cost depends on region & order size
        ship_mean = REGION_SHIPPING_BASE[region] + 1.4 * quantity
        shipping_cost = round(max(3.5, float(rng.normal(ship_mean, 2.8))), 2)

        # Delivery days depend on region & Q4 peak congestion
        del_mean, del_sd = REGION_DELIVERY_BASE[region]
        if dt.month in (11, 12):
            del_mean += 1.4
        delivery_days = int(np.clip(round(float(rng.normal(del_mean, del_sd))), 1, 18))

        # Payment method
        if region == "Asia-Pacific":
            pay_probs = [0.34, 0.18, 0.38, 0.10]
        elif segment == "Corporate":
            pay_probs = [0.50, 0.14, 0.08, 0.28]
        else:
            pay_probs = PAYMENT_WEIGHTS
        payment_method = str(rng.choice(PAYMENTS, p=pay_probs))

        # Order status: driven by delivery delays, deep discounts, and segment
        return_prob = 0.045
        if delivery_days >= 9:
            return_prob += 0.12
        if discount_pct >= 0.30:
            return_prob += 0.08
        if category == "Apparel":
            return_prob += 0.045
        if segment == "Corporate":
            return_prob *= 0.55
        cancel_prob = 0.035 if segment != "Corporate" else 0.02
        completed_prob = max(0.50, 1.0 - return_prob - cancel_prob)
        norm = completed_prob + return_prob + cancel_prob
        order_status = str(
            rng.choice(
                ["Completed", "Returned", "Cancelled"],
                p=[completed_prob / norm, return_prob / norm, cancel_prob / norm],
            )
        )

        # Customer rating: strongly influenced by delivery speed, category quality, & status
        rating_base = 4.45
        if category in ("Beauty & Health", "Home & Kitchen"):
            rating_base += 0.15
        if delivery_days >= 9:
            rating_base -= 1.45
        elif delivery_days >= 7:
            rating_base -= 0.55
        if order_status == "Returned":
            rating_base -= 1.20
        elif order_status == "Cancelled":
            rating_base -= 0.90
        customer_rating = round(float(np.clip(rng.normal(rating_base, 0.48), 1.0, 5.0)), 1)

        rows.append({
            "order_id": order_id,
            "order_date": _format_messy_date(dt, rng),
            "customer_id": cid,
            "customer_segment": segment,
            "region": region,
            "category": category,
            "sub_category": sub_category,
            "payment_method": payment_method,
            "quantity": quantity,
            "unit_price": unit_price,
            "unit_cost": unit_cost,
            "discount_pct": discount_pct,
            "shipping_cost": shipping_cost,
            "delivery_days": delivery_days,
            "customer_rating": customer_rating,
            "order_status": order_status,
        })

    df = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Inject Realistic Raw Data Quality Problems
    # ------------------------------------------------------------------
    n = len(df)

    # 1. Categorical formatting noise (casing, trailing spaces, abbreviations)
    region_noise = {
        "North America": ["NA", "N. America", "north america ", "North America "],
        "Europe": ["EU", " europe", "EUROPE"],
        "Asia-Pacific": ["APAC", "Asia Pacific", "asia-pacific"],
        "Latin America": ["LATAM", "latin america", "Latin America "],
    }
    segment_noise = {
        "Consumer": ["consumer ", "CONSUMER", "Consumer "],
        "Corporate": ["CORP", "corporate", "Corporate "],
        "Small Business": ["Small Biz", "SMB", "small business"],
    }
    category_noise = {
        "Electronics": ["electronics", "ELECTRONICS", "Electronics "],
        "Home & Kitchen": ["Home & kitchen ", "HOME & KITCHEN", "Home and Kitchen"],
        "Apparel": ["Apparel & Fashion", "apparel", "APPAREL"],
        "Beauty & Health": ["Beauty/Health", "beauty & health"],
        "Sports & Outdoors": ["Sports & outdoors ", "Sports/Outdoors"],
    }
    status_noise = {
        "Completed": ["completed", "COMPLETED", "Complete"],
        "Returned": ["RETURNED", "returned ", "Return"],
        "Cancelled": ["Canceled", "cancelled ", "CANCELLED"],
    }
    payment_noise = {
        "Credit Card": ["credit card", "CC", "Credit Card "],
        "PayPal": ["paypal ", "PAYPAL"],
        "UPI / Digital Wallet": ["Digital Wallet", "UPI", "upi / digital wallet"],
        "Bank Transfer": ["bank_transfer", "Bank transfer"],
    }

    df["region"] = [
        _inject_categorical_noise(v, region_noise, rng, prob=0.14) for v in df["region"]
    ]
    df["customer_segment"] = [
        _inject_categorical_noise(v, segment_noise, rng, prob=0.12) for v in df["customer_segment"]
    ]
    df["category"] = [
        _inject_categorical_noise(v, category_noise, rng, prob=0.11) for v in df["category"]
    ]
    df["order_status"] = [
        _inject_categorical_noise(v, status_noise, rng, prob=0.10) for v in df["order_status"]
    ]
    df["payment_method"] = [
        _inject_categorical_noise(v, payment_noise, rng, prob=0.10) for v in df["payment_method"]
    ]

    # 2. Numeric outliers & impossible entries BEFORE string formatting
    # Quantity outliers: negative, zero, extreme typo
    qty_neg_idx = rng.choice(n, size=14, replace=False)
    df.loc[qty_neg_idx, "quantity"] = rng.choice([-1, -2, -3], size=14)
    qty_zero_idx = rng.choice(n, size=10, replace=False)
    df.loc[qty_zero_idx, "quantity"] = 0
    qty_high_idx = rng.choice(n, size=18, replace=False)
    df.loc[qty_high_idx, "quantity"] = rng.choice([75, 120, 180, 250], size=18)

    # Unit price anomalies: negative prices & 10x/100x decimal-shift errors
    price_neg_idx = rng.choice(n, size=12, replace=False)
    df.loc[price_neg_idx, "unit_price"] = -df.loc[price_neg_idx, "unit_price"].abs()
    price_spike_idx = rng.choice(n, size=20, replace=False)
    df.loc[price_spike_idx, "unit_price"] = (
        df.loc[price_spike_idx, "unit_price"] * rng.choice([10.0, 25.0, 50.0], size=20)
    ).round(2)

    # Discount anomalies: entered as whole % (e.g. 15 instead of 0.15), negatives, or > 100%
    disc_whole_idx = rng.choice(n, size=48, replace=False)
    df.loc[disc_whole_idx, "discount_pct"] = rng.choice([5.0, 10.0, 15.0, 20.0, 25.0], size=48)
    disc_bad_idx = rng.choice(n, size=15, replace=False)
    df.loc[disc_bad_idx, "discount_pct"] = rng.choice([-0.10, -0.05, 1.25, 1.50], size=15)

    # Shipping cost outliers
    ship_spike_idx = rng.choice(n, size=16, replace=False)
    df.loc[ship_spike_idx, "shipping_cost"] = rng.choice([185.0, 240.0, 399.99], size=16)

    # Delivery days anomalies: negatives & extreme delays (60–110 days)
    del_neg_idx = rng.choice(n, size=12, replace=False)
    df.loc[del_neg_idx, "delivery_days"] = rng.choice([-1, -3, -5], size=12)
    del_spike_idx = rng.choice(n, size=18, replace=False)
    df.loc[del_spike_idx, "delivery_days"] = rng.integers(55, 115, size=18)

    # Out-of-range ratings
    rating_bad_idx = rng.choice(n, size=14, replace=False)
    df.loc[rating_bad_idx, "customer_rating"] = rng.choice([0.0, 5.5, 6.2, 7.0], size=14)

    # 3. Inject Missing Values (NaN / empty / 'N/A' / 'Unknown')
    missing_rates = {
        "customer_rating": 0.135,
        "discount_pct": 0.055,
        "shipping_cost": 0.045,
        "delivery_days": 0.040,
        "region": 0.038,
        "customer_segment": 0.035,
        "payment_method": 0.030,
        "unit_price": 0.025,
        "quantity": 0.020,
        "order_date": 0.008,
    }
    for col, rate in missing_rates.items():
        m_idx = rng.choice(n, size=int(n * rate), replace=False)
        df.loc[m_idx, col] = np.nan

    # Add a few malformed date strings & string nulls
    malformed_date_idx = rng.choice(n, size=6, replace=False)
    df.loc[malformed_date_idx, "order_date"] = rng.choice(["TBD", "not_a_date", "2024-13-45"], size=6)
    str_null_idx = rng.choice(n, size=18, replace=False)
    df.loc[str_null_idx, "region"] = rng.choice(["N/A", "Unknown", ""], size=18)

    # 4. Format ~16% of unit_price values as dirty currency strings ('$1,299.99' or 'USD 149.50')
    df["unit_price"] = df["unit_price"].astype(object)
    valid_price_idx = df.index[df["unit_price"].notna()].to_numpy()
    dirty_price_idx = rng.choice(valid_price_idx, size=int(len(valid_price_idx) * 0.16), replace=False)
    for i in dirty_price_idx:
        val = float(df.at[i, "unit_price"])
        if rng.random() < 0.75:
            df.at[i, "unit_price"] = f"${val:,.2f}"
        else:
            df.at[i, "unit_price"] = f"USD {val:.2f}"

    # 5. Inject Exact Duplicates (~65 rows) + Partial Duplicate order_ids (~25 rows)
    exact_dup_rows = df.sample(n=65, random_state=seed)
    partial_dup_rows = df.sample(n=25, random_state=seed + 7).copy()
    # Slight discrepancy in partial duplicates (e.g., missing rating or whitespace in region)
    partial_dup_rows["customer_rating"] = np.nan
    partial_dup_rows["payment_method"] = partial_dup_rows["payment_method"].astype(str) + " "

    df_raw = pd.concat([df, exact_dup_rows, partial_dup_rows], ignore_index=True)
    # Shuffle rows so duplicates and dates are scattered realistically
    df_raw = df_raw.sample(frac=1.0, random_state=seed + 99).reset_index(drop=True)

    return df_raw


def main() -> None:
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_raw = generate_raw_ecommerce_dataset()
    df_raw.to_csv(RAW_DATA_PATH, index=False)
    print(f"Generated raw dataset at: {RAW_DATA_PATH}")
    print(f"Shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
    print(f"Total missing cells (NaN): {int(df_raw.isna().sum().sum()):,}")
    print(f"Exact duplicate rows: {int(df_raw.duplicated().sum()):,}")
    print(f"Duplicate order_ids: {int(df_raw.duplicated(subset=['order_id']).sum()):,}")


if __name__ == "__main__":
    main()

