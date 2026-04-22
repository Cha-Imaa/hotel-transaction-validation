import numpy as np
import pandas as pd

# ADR = revenue / room_nights (average daily rate)
# $20 minimum feels safe, $2000 max covers luxury hotels
# revisit these if you're working with a different market
ADR_MIN = 20
ADR_MAX = 2000


def load_and_preprocess(filepath: str) -> pd.DataFrame:
    print(f"  reading: {filepath}")
    df = pd.read_csv(filepath)

    # tidy column names so we don't deal with spaces or mixed case later
    df.columns = df.columns.str.strip().str.lower()

    # strip whitespace from all string columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    # treat empty strings and "nan" strings as actual nulls
    df = df.replace({"": np.nan, "nan": np.nan, "None": np.nan})

    # assuming DD/MM/YYYY based on the sample data
    # unparseable dates become NaT and get caught as missing values in check 1
    for col in ["booking_date", "checkin_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True)

    for col in ["revenue", "room_nights"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["status"] = df["status"].astype(str).str.upper().str.strip()

    # compute ADR here so both validator and anomaly detector can use it
    # guard against division by zero just in case
    df["adr"] = np.where(
        (df["room_nights"] > 0) & df["revenue"].notna() & df["room_nights"].notna(),
        df["revenue"] / df["room_nights"],
        np.nan,
    )

    print(f"  loaded {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def run_validation(df: pd.DataFrame) -> pd.DataFrame:
    all_flags = []

    # ------------------------------------------------------------------
    # check 1: missing values
    # catch any null in any column, doesn't matter which one
    # ------------------------------------------------------------------
    for col in df.columns:
        for idx in df[df[col].isnull()].index:
            all_flags.append({
                "transaction_id": df.loc[idx, "transaction_id"],
                "row_index": idx,
                "check": "MISSING_VALUE",
                "column": col,
                "value": None,
                "description": f"column '{col}' is null",
            })
    _print_check("missing values", all_flags, "MISSING_VALUE")

    # ------------------------------------------------------------------
    # check 2: negative revenue
    # negative revenue is a data entry error, not a refund notation
    # a cancelled booking should have 0 revenue, not -200
    # ------------------------------------------------------------------
    neg_mask = df["revenue"].notna() & (df["revenue"] < 0)
    for idx, row in df[neg_mask].iterrows():
        all_flags.append({
            "transaction_id": row["transaction_id"],
            "row_index": idx,
            "check": "NEGATIVE_REVENUE",
            "column": "revenue",
            "value": row["revenue"],
            "description": f"revenue is negative ({row['revenue']})",
        })
    _print_check("negative revenue", all_flags, "NEGATIVE_REVENUE")

    # ------------------------------------------------------------------
    # check 3: confirmed booking with zero revenue
    # zero revenue is only acceptable for cancelled bookings (full refund)
    # ------------------------------------------------------------------
    zero_mask = df["revenue"].notna() & (df["revenue"] == 0) & (df["status"] == "CONFIRMED")
    for idx, row in df[zero_mask].iterrows():
        all_flags.append({
            "transaction_id": row["transaction_id"],
            "row_index": idx,
            "check": "ZERO_REVENUE_CONFIRMED",
            "column": "revenue",
            "value": row["revenue"],
            "description": "revenue is 0 but status is CONFIRMED",
        })
    _print_check("zero revenue on CONFIRMED", all_flags, "ZERO_REVENUE_CONFIRMED")

    # ------------------------------------------------------------------
    # check 4: invalid room nights
    # you can't stay for 0 nights, and negative makes no sense either
    # ------------------------------------------------------------------
    inv_rn_mask = df["room_nights"].notna() & (df["room_nights"] <= 0)
    for idx, row in df[inv_rn_mask].iterrows():
        all_flags.append({
            "transaction_id": row["transaction_id"],
            "row_index": idx,
            "check": "INVALID_ROOM_NIGHTS",
            "column": "room_nights",
            "value": row["room_nights"],
            "description": f"room_nights is {row['room_nights']} — must be at least 1",
        })
    _print_check("invalid room nights", all_flags, "INVALID_ROOM_NIGHTS")

    # ------------------------------------------------------------------
    # check 5: checkin before booking date
    # a guest can't check in before they made the reservation
    # ------------------------------------------------------------------
    both_dates = df["booking_date"].notna() & df["checkin_date"].notna()
    chrono_mask = both_dates & (df["checkin_date"] < df["booking_date"])
    for idx, row in df[chrono_mask].iterrows():
        all_flags.append({
            "transaction_id": row["transaction_id"],
            "row_index": idx,
            "check": "CHECKIN_BEFORE_BOOKING",
            "column": "checkin_date",
            "value": str(row["checkin_date"].date()),
            "description": f"checkin ({row['checkin_date'].date()}) is before booking ({row['booking_date'].date()})",
        })
    _print_check("checkin before booking", all_flags, "CHECKIN_BEFORE_BOOKING")

    # ------------------------------------------------------------------
    # check 6: same day booking and checkin (walk-in)
    # not necessarily wrong but unusual for a reservation system
    # flagging as a soft warning rather than a hard error
    # ------------------------------------------------------------------
    same_day_mask = both_dates & (df["checkin_date"] == df["booking_date"])
    for idx, row in df[same_day_mask].iterrows():
        all_flags.append({
            "transaction_id": row["transaction_id"],
            "row_index": idx,
            "check": "SAME_DAY_BOOKING",
            "column": "checkin_date",
            "value": str(row["checkin_date"].date()),
            "description": "booking and checkin on the same day — possible walk-in",
        })
    _print_check("same-day booking", all_flags, "SAME_DAY_BOOKING")

    # ------------------------------------------------------------------
    # check 7: ADR plausibility
    # ADR = revenue / room_nights, should fall within a reasonable range
    # TODO: could make ADR_MIN / ADR_MAX configurable via CLI args later
    # ------------------------------------------------------------------
    for idx, row in df.iterrows():
        rev = row["revenue"]
        rn = row["room_nights"]
        if pd.notna(rev) and pd.notna(rn) and rn > 0:
            adr = rev / rn
            if adr < ADR_MIN or adr > ADR_MAX:
                all_flags.append({
                    "transaction_id": row["transaction_id"],
                    "row_index": idx,
                    "check": "ADR_OUT_OF_RANGE",
                    "column": "revenue / room_nights",
                    "value": round(adr, 2),
                    "description": f"ADR = {round(adr, 2)}, expected between {ADR_MIN} and {ADR_MAX}",
                })
    _print_check("ADR out of range", all_flags, "ADR_OUT_OF_RANGE")

    # ------------------------------------------------------------------
    # check 8: duplicate transactions
    # same hotel + customer + dates + revenue + nights + status but different ID
    # flagging both rows and letting a human decide which one to keep
    # ------------------------------------------------------------------
    dup_cols = ["hotel_id", "booking_date", "checkin_date", "revenue", "room_nights", "customer_id", "status"]
    dup_mask = df.duplicated(subset=dup_cols, keep=False)
    for idx, row in df[dup_mask].iterrows():
        all_flags.append({
            "transaction_id": row["transaction_id"],
            "row_index": idx,
            "check": "DUPLICATE_TRANSACTION",
            "column": "multiple",
            "value": None,
            "description": "looks like a duplicate — same hotel/customer/dates/revenue/nights/status",
        })
    _print_check("duplicate transactions", all_flags, "DUPLICATE_TRANSACTION")

    report = pd.DataFrame(all_flags)
    total_tx = report["transaction_id"].nunique() if not report.empty else 0
    print(f"\n  total: {len(report)} issue(s) across {total_tx} transaction(s)")
    return report


def build_flagged_dataset(df: pd.DataFrame, validation_report: pd.DataFrame) -> pd.DataFrame:
    # adds has_issue and issue_types columns to the original dataframe
    # so anyone looking at the CSV can see at a glance what's wrong with each row
    flagged_ids = set(validation_report["transaction_id"].tolist()) if not validation_report.empty else set()

    df_out = df.copy()
    df_out["has_issue"] = df_out["transaction_id"].isin(flagged_ids)

    if not validation_report.empty:
        issue_summary = (
            validation_report
            .groupby("transaction_id")["check"]
            .apply(lambda x: " | ".join(sorted(set(x))))
            .reset_index()
            .rename(columns={"check": "issue_types"})
        )
        df_out = df_out.merge(issue_summary, on="transaction_id", how="left")
    else:
        df_out["issue_types"] = None

    df_out["issue_types"] = df_out["issue_types"].fillna("CLEAN")
    return df_out


def _print_check(label, flags, check_name):
    count = sum(1 for f in flags if f["check"] == check_name)
    mark = "!" if count else "ok"
    print(f"  [{mark}] {label}: {count} issue(s)")