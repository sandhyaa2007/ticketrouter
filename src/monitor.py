
import os
import json
import requests
import pandas as pd

from datetime import datetime, timezone
from evidently import Report
from evidently.presets import DataDriftPreset

API_URL = os.getenv(
    "TICKETROUTER_API_URL",
    "https://sandhyaa-ticketrouter.onrender.com/api/tickets"
)

REFERENCE_PATH = "reference_monitoring.csv"
REPORT_DIR = "reports"
MIN_CURRENT_RECORDS = 30


def build_monitoring_features(df, text_column=None, queue_column="queue"):
    """Create privacy-safe monitoring features."""

    if text_column:
        text = df[text_column].fillna("").astype(str)
    else:
        text = (
            df["subject"].fillna("").astype(str)
            + " "
            + df["description"].fillna("").astype(str)
        )

    return pd.DataFrame({
        "text_length": text.str.len().astype("float64"),
        "word_count": text.str.split().str.len().astype("float64"),
        "queue": df[queue_column].astype(str)
    })


def fetch_production_tickets():
    response = requests.get(API_URL, timeout=60)
    response.raise_for_status()

    tickets = response.json().get("tickets", [])

    if not tickets:
        raise RuntimeError("No production tickets available.")

    return pd.DataFrame([
        {
            "subject": t.get("subject") or "",
            "description": t.get("description") or "",
            "queue": t.get("predicted_queue") or "Unknown"
        }
        for t in tickets
    ])


def run_monitoring():
    os.makedirs(REPORT_DIR, exist_ok=True)

    reference = pd.read_csv(REFERENCE_PATH)

    required_columns = {"text_length", "word_count", "queue"}

    if not required_columns.issubset(reference.columns):
        raise ValueError(
            f"Reference dataset missing columns: "
            f"{required_columns - set(reference.columns)}"
        )

    reference["text_length"] = reference["text_length"].astype("float64")
    reference["word_count"] = reference["word_count"].astype("float64")

    production_raw = fetch_production_tickets()
    current = build_monitoring_features(production_raw)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    json_path = f"{REPORT_DIR}/monitoring_status_{timestamp}.json"
    html_path = f"{REPORT_DIR}/drift_report_{timestamp}.html"

    # Do not run statistical drift tests on an extremely small sample.
    if len(current) < MIN_CURRENT_RECORDS:

        output = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "INSUFFICIENT DATA",
            "reference_records": len(reference),
            "current_records": len(current),
            "minimum_required_records": MIN_CURRENT_RECORDS,
            "note": (
                "Not enough production tickets for reliable drift analysis. "
                "Collect more data and run monitoring again."
            ),
            "features": []
        }

        with open(json_path, "w") as f:
            json.dump(output, f, indent=2)

        html = f"""
        <html>
        <head><title>TicketRouter Monitoring Report</title></head>
        <body>
        <h1>TicketRouter Monitoring Report</h1>
        <h2>Status: INSUFFICIENT DATA</h2>
        <p>Reference records: {len(reference)}</p>
        <p>Current production records: {len(current)}</p>
        <p>Minimum required records: {MIN_CURRENT_RECORDS}</p>
        <p>No drift conclusion was made because the production sample
        is too small for reliable statistical analysis.</p>
        </body>
        </html>
        """

        with open(html_path, "w") as f:
            f.write(html)

        print(json.dumps(output, indent=2))
        print(f"HTML report: {html_path}")
        print(f"JSON report: {json_path}")

        return output

    # Analyze numeric features only.
    # Queue distribution is excluded from Evidently due to
    # categorical/text feature compatibility issues.
    reference_numeric = reference[["text_length", "word_count"]].copy()
    current_numeric = current[["text_length", "word_count"]].copy()

    report = Report([
        DataDriftPreset(
            num_method="wasserstein",
            include_tests=False
        )
    ])

    snapshot = report.run(
        current_data=current_numeric,
        reference_data=reference_numeric
    )

    snapshot.save_html(html_path)

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "DRIFT ANALYSIS COMPLETED",
        "reference_records": len(reference),
        "current_records": len(current),
        "analyzed_features": ["text_length", "word_count"],
        "note": "Numeric feature drift analysis completed.",
        "html_report": html_path
    }

    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    print(json.dumps(output, indent=2))
    print(f"HTML report: {html_path}")
    print(f"JSON report: {json_path}")

    return output


if __name__ == "__main__":
    run_monitoring()
