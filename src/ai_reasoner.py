import json
import os
import time

import pandas as pd
import requests

MODEL = "gpt-4o-mini"
GPT_URL = "https://api.openai.com/v1/chat/completions"


def run_ai_reasoning(df, validation_report, anomaly_report):
    api_key = os.environ.get("GPT_API_KEY", "")
    if not api_key:
        print("  [!] GPT_API_KEY not set — skipping AI reasoning")
        return {"overall_summary": "skipped (no api key)", "per_transaction": []}

    flagged_val  = set(validation_report["transaction_id"].unique()) if not validation_report.empty else set()
    flagged_anom = set(anomaly_report["transaction_id"].unique())    if not anomaly_report.empty  else set()
    all_flagged  = sorted(flagged_val | flagged_anom)

    print(f"  sending {len(all_flagged)} flagged transaction(s) to {MODEL}...")

    results = []
    for i, tid in enumerate(all_flagged, start=1):
        val_flags  = validation_report[validation_report["transaction_id"] == tid]["check"].tolist()        if not validation_report.empty else []
        anom_flags = anomaly_report[anomaly_report["transaction_id"] == tid]["anomaly_check"].tolist()  if not anomaly_report.empty  else []

        prompt    = _build_record_prompt(df, tid, val_flags, anom_flags)
        raw       = ""
        reasoning = None

        try:
            raw = _call_gpt(api_key, prompt)
            # sometimes the model wraps the json in markdown fences, strip them
            raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            reasoning = json.loads(raw)
        except requests.exceptions.HTTPError as e:
            print(f"  [!] http error for {tid}: {e.response.status_code}")
            reasoning = {"error": str(e), "severity": "ERROR"}
        except json.JSONDecodeError as e:
            print(f"  [!] json parse failed for {tid}: {e}")
            reasoning = {"error": str(e), "raw": raw, "severity": "ERROR"}
        except Exception as e:
            print(f"  [!] unexpected error for {tid}: {type(e).__name__}: {e}")
            reasoning = {"error": str(e), "severity": "ERROR"}

        results.append({
            "transaction_id": tid,
            "flags":          val_flags,
            "anomalies":      anom_flags,
            "ai_reasoning":   reasoning,
        })
        print(f"  [{i}/{len(all_flagged)}] {tid} — severity: {reasoning.get('severity', '?')}")

        # small sleep to avoid hitting rate limits
        time.sleep(0.3)

    # second call — overall summary of the whole dataset
    print("  generating overall summary...")
    severity_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for r in results:
        sev = r.get("ai_reasoning", {}).get("severity", "")
        if sev in severity_counts:
            severity_counts[sev] += 1

    overall_summary = "summary generation failed"
    try:
        overall_summary = _call_gpt(api_key, _build_summary_prompt(results, severity_counts))
        print("  overall summary done")
    except Exception as e:
        print(f"  [!] summary failed: {e}")

    return {
        "overall_summary":    overall_summary,
        "severity_breakdown": severity_counts,
        "per_transaction":    results,
    }


def _call_gpt(api_key, prompt):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
    }
    response = requests.post(GPT_URL, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def _safe_val(v):
    if hasattr(v, "isoformat"):
        return v.isoformat()
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _build_record_prompt(df, tid, val_flags, anom_flags):
    row = df[df["transaction_id"] == tid].iloc[0]
    record = {k: _safe_val(row[k]) for k in
              ["transaction_id", "hotel_id", "booking_date", "checkin_date",
               "revenue", "room_nights", "customer_id", "status", "adr"]}

    return f"""You are a hotel data quality analyst. Assess this flagged transaction.

SEVERITY GUIDE:
- HIGH: potential fraud, large unexplained revenue gap, duplicate charge
- MEDIUM: rule violation needing correction but no major financial impact
- LOW: edge case or unusual but explainable value

TRANSACTION:
{json.dumps(record, indent=2)}

VALIDATION FLAGS: {val_flags if val_flags else "none"}
ANOMALY FLAGS: {anom_flags if anom_flags else "none"}

Return ONLY valid JSON, no markdown:
{{
  "explanation": "one sentence on what is wrong",
  "likely_cause": "most probable root cause",
  "corrective_action": "specific fix",
  "severity": "HIGH | MEDIUM | LOW"
}}"""


def _build_summary_prompt(results, severity_counts):
    return f"""You are a data quality analyst reviewing flagged hotel booking transactions.

FULL RESULTS:
{json.dumps(results, indent=2)}

SEVERITY BREAKDOWN: {json.dumps(severity_counts)}

Write a short practical summary covering:
1. Overall state of the dataset
2. Most urgent issues and which transactions to prioritise
3. Any patterns (same hotel, same customer, repeated error type)
4. Recommended actions for the data team

Keep it concise. Short paragraphs, no bullet walls."""