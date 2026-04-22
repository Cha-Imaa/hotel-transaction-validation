import argparse
import os
import sys
import time
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from src.validator import load_and_preprocess, run_validation, build_flagged_dataset
from src.anomaly_detector import run_anomaly_detection
from src.ai_reasoner import run_ai_reasoning
from src.exporter import save_outputs

# create the data folder
os.makedirs("data", exist_ok=True)

def parse_args():
    parser = argparse.ArgumentParser(description="Hotel booking transaction validation pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output", default="outputs/", help="Where to save results")
    parser.add_argument("--skip-ai", action="store_true", help="Skip AI reasoning step")
    return parser.parse_args()


def main():
    args = parse_args()
    start = time.time()

    print("╔══════════════════════════════════════════════════════╗")
    print("║     Hotel Booking Transaction Validation Pipeline    ║")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"  started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  input   : {args.input}")
    print(f"  output  : {args.output}")
    print(f"  ai      : {'disabled' if args.skip_ai else 'enabled'}")
    print()

    # step 1
    print("─" * 54)
    print("  STEP 1/4  Load & Preprocess")
    print("─" * 54)
    df = load_and_preprocess(args.input)

    # step 2
    print()
    print("─" * 54)
    print("  STEP 2/4  Data Validation")
    print("─" * 54)
    validation_report = run_validation(df)
    flagged_df = build_flagged_dataset(df, validation_report)

    # step 3
    print()
    print("─" * 54)
    print("  STEP 3/4  Anomaly Detection")
    print("─" * 54)
    anomaly_report = run_anomaly_detection(df)

    # step 4
    print()
    print("─" * 54)
    print("  STEP 4/4  AI Reasoning")
    print("─" * 54)
    if args.skip_ai:
        print("  skipped via --skip-ai flag")
        ai_output = {"overall_summary": "Skipped.", "per_transaction": []}
    else:
        ai_output = run_ai_reasoning(df, validation_report, anomaly_report)

    # save
    print()
    print("─" * 54)
    print("  EXPORT  Saving results")
    print("─" * 54)
    save_outputs(args.output, flagged_df, validation_report, anomaly_report, ai_output)

    # final summary
    elapsed = time.time() - start
    n_clean = (~flagged_df["has_issue"]).sum()

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║                  PIPELINE COMPLETE                  ║")
    print("╠══════════════════════════════════════════════════════╣")
    print(f"║  total rows         : {len(df):<31}║")
    print(f"║  clean records      : {n_clean:<31}║")
    print(f"║  validation issues  : {len(validation_report):<31}║")
    print(f"║  anomaly flags      : {len(anomaly_report):<31}║")
    print(f"║  time elapsed       : {elapsed:<28.1f}s   ║")
    print("╠══════════════════════════════════════════════════════╣")
    print(f"║  results saved to   : {args.output:<31}║")
    print("╚══════════════════════════════════════════════════════╝")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\n  [error] file not found: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n  [error] pipeline failed: {type(e).__name__}: {e}")
        sys.exit(1)