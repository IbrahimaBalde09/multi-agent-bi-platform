from pathlib import Path
import os
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = BASE_DIR / "data" / "sales.csv"
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "bi_platform")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

DB_USER_ENCODED = quote_plus(DB_USER)
DB_PASSWORD_ENCODED = quote_plus(DB_PASSWORD)

DATABASE_URL = (
    f"postgresql+psycopg2://{DB_USER_ENCODED}:{DB_PASSWORD_ENCODED}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

engine = create_engine(
    DATABASE_URL,
    connect_args={
        "client_encoding": "utf8"
    }
)


def init_database():
    print(f"CSV utilisé : {DATA_PATH}")
    print(f"Base utilisée : {DB_NAME}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Fichier introuvable : {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS sales"))

    df.to_sql(
        "sales",
        engine,
        if_exists="replace",
        index=False
    )

    print("Table sales créée avec succès dans PostgreSQL.")
    print(f"{len(df)} lignes importées.")


if __name__ == "__main__":
    init_database()