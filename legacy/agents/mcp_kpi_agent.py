import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sales.csv"


def get_kpis_from_mcp():
    """
    Version temporaire.
    Dans la prochaine étape,
    cette fonction appellera réellement MCP.
    """

    df = pd.read_csv(DATA_PATH)

    return {
        "total_revenue": int(df["revenue"].sum()),
        "total_quantity": int(df["quantity"].sum()),
        "best_product": (
            df.groupby("product")["revenue"]
            .sum()
            .idxmax()
        ),
        "best_region": (
            df.groupby("region")["revenue"]
            .sum()
            .idxmax()
        )
    }