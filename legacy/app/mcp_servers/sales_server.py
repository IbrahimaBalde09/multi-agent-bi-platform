import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sqlalchemy import text

from mcp.server.fastmcp import FastMCP
from utils.db_connection import get_engine

mcp = FastMCP("sales-bi-server")


@mcp.tool()
def get_sales_data() -> str:
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM sales", engine)
    return df.to_string(index=False)


@mcp.tool()
def run_sales_query(query: str) -> str:
    engine = get_engine()

    with engine.connect() as conn:
        result = conn.execute(text(query))
        rows = result.fetchall()
        columns = result.keys()

    df = pd.DataFrame(rows, columns=columns)
    return df.to_string(index=False)


@mcp.tool()
def get_sales_kpis() -> dict:
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM sales", engine)

    return {
        "total_revenue": float(df["revenue"].sum()),
        "total_quantity": int(df["quantity"].sum()),
        "best_product": df.groupby("product")["revenue"].sum().idxmax(),
        "best_region": df.groupby("region")["revenue"].sum().idxmax()
    }


@mcp.tool()
def get_revenue_by_region() -> str:
    query = """
    SELECT region,
           SUM(revenue) AS total_revenue
    FROM sales
    GROUP BY region
    ORDER BY total_revenue DESC
    """

    return run_sales_query(query)


if __name__ == "__main__":
    mcp.run()