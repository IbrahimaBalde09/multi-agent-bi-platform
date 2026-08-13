from pathlib import Path

import pandas as pd

from sklearn.linear_model import LinearRegression

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sales.csv"


def forecast_sales():

    df = pd.read_csv(DATA_PATH)

    monthly_sales = (
        df.groupby(df["date"].str[:7])["revenue"]
        .sum()
        .reset_index()
    )

    monthly_sales["month_index"] = range(
        len(monthly_sales)
    )

    X = monthly_sales[["month_index"]]
    y = monthly_sales["revenue"]

    model = LinearRegression()
    model.fit(X, y)

    next_month = [[len(monthly_sales)]]

    prediction = model.predict(next_month)[0]

    return {
        "historical": monthly_sales,
        "prediction": round(float(prediction), 2)
    }