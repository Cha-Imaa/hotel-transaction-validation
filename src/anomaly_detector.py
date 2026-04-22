import numpy as np
import pandas as pd

# anything beyond 2.5 standard deviations is worth flagging
# 3.0 was too lenient for this dataset, 2.0 flagged too many normal records
Z_THRESHOLD = 2.5


def run_anomaly_detection(df: pd.DataFrame) -> pd.DataFrame:
    all_flags = []

    # ------------------------------------------------------------------
    # anomaly 1 —> revenue IQR outliers
    # standard IQR method: flag anything below Q1-1.5*IQR or above Q3+1.5*IQR
    # ------------------------------------------------------------------
    Q1 = df["revenue"].quantile(0.25)
    Q3 = df["revenue"].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    rev_outlier_mask = df["revenue"].notna() & ((df["revenue"] < lower) | (df["revenue"] > upper))
    for idx, row in df[rev_outlier_mask].iterrows():
        direction = "HIGH" if row["revenue"] > upper else "LOW"
        all_flags.append({
            "transaction_id": row["transaction_id"],
            "row_index": idx,
            "anomaly_check": "REVENUE_IQR_OUTLIER",
            "column": "revenue",
            "value": row["revenue"],
            "direction": direction,
            "description": f"revenue {row['revenue']} is {direction} — IQR bounds [{lower:.1f}, {upper:.1f}]",
        })
    _print_anomaly("revenue IQR outlier", all_flags, "REVENUE_IQR_OUTLIER")

    # ------------------------------------------------------------------
    # anomaly 2 —> revenue z-score
    # second perspective on the same column, catches outliers IQR might miss
    # on skewed distributions IQR tends to be more reliable but both together
    # give a clearer picture
    # ------------------------------------------------------------------
    rev_valid = df["revenue"].dropna()
    z_scores = (rev_valid - rev_valid.mean()) / rev_valid.std()
    df_temp = df.copy()
    df_temp["_z"] = z_scores.abs()

    for idx, row in df_temp[df_temp["_z"] > Z_THRESHOLD].iterrows():
        direction = "HIGH" if row["revenue"] > rev_valid.mean() else "LOW"
        all_flags.append({
            "transaction_id": row["transaction_id"],
            "row_index": idx,
            "anomaly_check": "REVENUE_ZSCORE_OUTLIER",
            "column": "revenue",
            "value": row["revenue"],
            "direction": direction,
            "description": f"revenue z-score = {row['_z']:.2f} (threshold is {Z_THRESHOLD})",
        })
    _print_anomaly("revenue z-score outlier", all_flags, "REVENUE_ZSCORE_OUTLIER")

    # ------------------------------------------------------------------
    # anomaly 3 —> ADR IQR outliers
    # ADR is a better signal than raw revenue because it normalises for
    # how many nights were booked — a $1500 booking for 5 nights is fine,
    # the same amount for 1 night is suspicious
    # ------------------------------------------------------------------
    Q1_adr = df["adr"].quantile(0.25)
    Q3_adr = df["adr"].quantile(0.75)
    IQR_adr = Q3_adr - Q1_adr
    adr_lower = Q1_adr - 1.5 * IQR_adr
    adr_upper = Q3_adr + 1.5 * IQR_adr

    adr_outlier_mask = df["adr"].notna() & ((df["adr"] < adr_lower) | (df["adr"] > adr_upper))
    for idx, row in df[adr_outlier_mask].iterrows():
        direction = "HIGH" if row["adr"] > adr_upper else "LOW"
        all_flags.append({
            "transaction_id": row["transaction_id"],
            "row_index": idx,
            "anomaly_check": "ADR_IQR_OUTLIER",
            "column": "adr",
            "value": round(row["adr"], 2),
            "direction": direction,
            "description": f"ADR {row['adr']:.2f} is {direction} — bounds [{adr_lower:.1f}, {adr_upper:.1f}]",
        })
    _print_anomaly("ADR IQR outlier", all_flags, "ADR_IQR_OUTLIER")

    # ------------------------------------------------------------------
    # anomaly 4 —> same customer, same checkin date, different revenue
    # could be an amended booking or a copy-paste mistake
    # either way a human should look at these
    # ------------------------------------------------------------------
    multi = df.groupby("customer_id").filter(lambda x: len(x) > 1)
    for cid, group in multi.groupby("customer_id"):
        if group["checkin_date"].nunique() == 1 and group["revenue"].nunique() > 1:
            for idx, row in group.iterrows():
                all_flags.append({
                    "transaction_id": row["transaction_id"],
                    "row_index": idx,
                    "anomaly_check": "SAME_CUSTOMER_DATE_DIFF_REVENUE",
                    "column": "revenue",
                    "value": row["revenue"],
                    "direction": "INCONSISTENT",
                    "description": f"customer {cid} has bookings on the same date with different revenue values",
                })
    _print_anomaly("same customer/date, different revenue", all_flags, "SAME_CUSTOMER_DATE_DIFF_REVENUE")

    report = pd.DataFrame(all_flags)
    total_tx = report["transaction_id"].nunique() if not report.empty else 0
    print(f"\n  total: {len(report)} anomaly flag(s) across {total_tx} transaction(s)")
    return report


def _print_anomaly(label, flags, check_name):
    count = sum(1 for f in flags if f["anomaly_check"] == check_name)
    mark = "!" if count else "ok"
    print(f"  [{mark}] {label}: {count} flag(s)")