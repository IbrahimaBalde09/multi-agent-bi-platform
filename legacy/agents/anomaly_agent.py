from pathlib import Path
import pandas as pd
from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sales.csv"


def detect_anomalies():
    df = pd.read_csv(DATA_PATH)

    features = df[["quantity", "unit_price", "revenue"]]

    model = IsolationForest(
        contamination=0.15,
        random_state=42
    )

    df["anomaly_score"] = model.fit_predict(features)

    anomalies = df[df["anomaly_score"] == -1].copy()

    return anomalies.drop(columns=["anomaly_score"])