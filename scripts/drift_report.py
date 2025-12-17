import pandas as pd
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset
from evidently.legacy.pipeline.column_mapping import ColumnMapping
import os
REF_PATH = os.getenv("REF_PATH", "data/processed/train.csv")
CUR_PATH = os.getenv("CUR_PATH", "data/processed/test.csv")
OUT_HTML = os.getenv("OUT_HTML", "data/processed/drift_report.html")

def main():
    os.makedirs("drift", exist_ok=True)

    ref = pd.read_csv(REF_PATH)
    cur = pd.read_csv(CUR_PATH)

    column_mapping = ColumnMapping(
        target=None,
        prediction=None,
        numerical_features=ref.select_dtypes(include="number").columns.tolist(),
        categorical_features=ref.select_dtypes(exclude="number").columns.tolist(),
    )

    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=ref,
        current_data=cur,
        column_mapping=column_mapping,
    )

    report.save_html(OUT_HTML)
    print(f"Drift report saved to {OUT_HTML}")

if __name__ == "__main__":
    main()