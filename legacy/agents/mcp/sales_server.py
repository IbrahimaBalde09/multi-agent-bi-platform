from pathlib import Path
import pandas as pd
import duckdb

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("sales-bi-server")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sales.csv"


@mcp.tool()
def get_sales_data() -> str:
    """
    Retourne les données de ventes au format texte.
    """
    df = pd.read_csv(DATA_PATH)
    return df.to_string(index=False)


@mcp.tool()
def run_sales_query(query: str) -> str:
    """
    Exécute une requête SQL sur la table sales.
    """
    df = pd.read_csv(DATA_PATH)

    con = duckdb.connect()
    con.register("sales", df)

    try:
        result = con.execute(query).df()
        return result.to_string(index=False)

    finally:
        con.close()


@mcp.tool()
def get_sales_kpis() -> dict:
    """
    Calcule les KPI principaux des ventes.
    """
    df = pd.read_csv(DATA_PATH)

    total_revenue = int(df["revenue"].sum())
    total_quantity = int(df["quantity"].sum())
    best_product = df.groupby("product")["revenue"].sum().idxmax()
    best_region = df.groupby("region")["revenue"].sum().idxmax()

    return {
        "total_revenue": total_revenue,
        "total_quantity": total_quantity,
        "best_product": best_product,
        "best_region": best_region
    }


@mcp.tool()
def get_revenue_by_region() -> str:
    """
    Retourne le chiffre d'affaires total par région.
    """
    df = pd.read_csv(DATA_PATH)

    result = (
        df.groupby("region")["revenue"]
        .sum()
        .reset_index()
        .sort_values(by="revenue", ascending=False)
    )

    return result.to_string(index=False)


if __name__ == "__main__":
    mcp.run()