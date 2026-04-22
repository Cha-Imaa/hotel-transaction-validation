import json
import os

import pandas as pd


def save_outputs(output_dir, flagged_df, validation_report, anomaly_report, ai_output):
    os.makedirs(output_dir, exist_ok=True)

    # 1- flagged dataset as CSV
    csv_path = os.path.join(output_dir, "clean_flagged_dataset.csv")
    flagged_df.to_csv(csv_path, index=False)
    print(f"  saved: clean_flagged_dataset.csv  ({len(flagged_df)} rows)")

    # 2- validation report
    val_json = _validation_to_json(validation_report)
    _write_json(os.path.join(output_dir, "validation_report.json"), val_json)
    print(f"  saved: validation_report.json     ({len(val_json)} transaction(s))")

    # 3 — anomaly report
    anom_json = _anomaly_to_json(anomaly_report)
    _write_json(os.path.join(output_dir, "anomaly_report.json"), anom_json)
    print(f"  saved: anomaly_report.json        ({len(anom_json)} transaction(s))")

    # 4- AI reasoning output
    _write_json(os.path.join(output_dir, "ai_reasoning_output.json"), ai_output)
    n = len(ai_output.get("per_transaction", []))
    print(f"  saved: ai_reasoning_output.json   ({n} transaction(s) reasoned)")


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def _validation_to_json(report):
    if report.empty:
        return []
    result = []
    for tid, group in report.groupby("transaction_id"):
        issues = []
        for _, row in group.iterrows():
            issues.append({
                "check":       row["check"],
                "column":      row["column"],
                "value":       None if pd.isna(row["value"]) else row["value"],
                "description": row["description"],
            })
        result.append({
            "transaction_id": tid,
            "issue_count":    len(issues),
            "issues":         issues,
        })
    return result


def _anomaly_to_json(report):
    if report.empty:
        return []
    result = []
    for tid, group in report.groupby("transaction_id"):
        anomalies = []
        for _, row in group.iterrows():
            anomalies.append({
                "check":       row["anomaly_check"],
                "column":      row["column"],
                "value":       None if pd.isna(row["value"]) else row["value"],
                "direction":   row["direction"],
                "description": row["description"],
            })
        result.append({
            "transaction_id": tid,
            "anomaly_count":  len(anomalies),
            "anomalies":      anomalies,
        })
    return result