# Hotel Booking Transaction Validation Pipeline

A pipeline that processes hotel booking data, runs rule-based validation,
detects statistical anomalies, and uses GPT to explain issues and suggest fixes.

## Project Structure

```
hotel-validation-pipeline/
├── src/
│   ├── __init__.py
│   ├── validator.py
│   ├── anomaly_detector.py
│   ├── ai_reasoner.py
│   └── exporter.py
├── data/
│   └── transactions_validation_dataset.csv
├── outputs/
│   ├── clean_flagged_dataset.csv
│   ├── validation_report.json
│   ├── anomaly_report.json
│   └── ai_reasoning_output.json
├── main.py
├── requirements.txt
├── .env
└── README.md
```


## Setup

```bash
# clone the repository
git clone https://github.com/Cha-Imaa/hotel-transaction-validation.git

# move into the project folder
cd hotel-transaction-validation

# create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate       

# install dependencies
pip install -r requirements.txt

# add your OpenAI API key
echo "GPT_API_KEY=your-key-here" > .env

# create a folder for the data
mkdir data

# place your input file in data/
cp /path/to/transactions_validation_dataset.csv data/transactions_validation_dataset.csv
```

## Running

```bash
# full pipeline — validation + anomaly detection + AI reasoning
python main.py --input data/transactions_validation_dataset.csv --output outputs/

# skip AI if you don't have an API key or just want the rule-based output
python main.py --input data/transactions_validation_dataset.csv --skip-ai
```

## Outputs

| File | What it contains |
|------|-----------------|
| `clean_flagged_dataset.csv` | Original rows with `has_issue` and `issue_types` columns added |
| `validation_report.json` | All rule violations grouped by transaction |
| `anomaly_report.json` | Statistical outliers and cross-record inconsistencies |
| `ai_reasoning_output.json` | GPT explanation, likely cause, fix, and severity per transaction + overall summary |

## Validation Rules

| # | Check | Rule |
|---|-------|------|
| 1 | Missing values | Any null in any column |
| 2 | Negative revenue | revenue < 0 |
| 3 | Zero revenue on CONFIRMED | revenue == 0 and status == CONFIRMED |
| 4 | Invalid room nights | room_nights <= 0 |
| 5 | Check-in before booking | checkin_date < booking_date |
| 6 | Same-day booking | checkin_date == booking_date (flagged as warning) |
| 7 | ADR out of range | revenue / room_nights outside [$20, $2000] |
| 8 | Duplicate transaction | Same hotel / customer / dates / revenue / nights / status |

## Anomaly Detection

- **Revenue IQR** —> flags revenue below Q1−1.5×IQR or above Q3+1.5×IQR
- **Revenue Z-score** —> flags revenue more than 2.5 standard deviations from the mean
- **ADR IQR** —> same IQR method but on ADR (revenue per night), better signal for pricing anomalies
- **Cross-record inconsistency** —> same customer, same check-in date, different revenue values

## AI Reasoning

GPT-4o-mini is called only after all rule-based checks finish. For each flagged transaction
it receives the full record plus the detected flags, and returns:

- what is wrong
- the likely cause
- a specific corrective action
- severity: HIGH / MEDIUM / LOW

A second call produces an overall summary of the dataset with patterns and recommendations.


## Assumptions

- Dates are in DD/MM/YYYY format
- Negative revenue is a data entry error, not a refund notation
- CONFIRMED bookings must have revenue > 0
- Plausible ADR range is $20–$2,000 per night (covers budget to luxury)
- Same-day bookings are flagged as warnings, not hard errors