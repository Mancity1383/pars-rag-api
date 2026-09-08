import os
import sys

# Ensure src directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.config.logging import get_logger
from src.services.oracle_db import get_connection, get_pool, init_tables
from src.services.oracle_search_schema import ensure_oracle_text_schema

logger = get_logger(__name__)

if __name__ == "__main__":
    print("Testing Oracle DB Connection Pool & Initializing Tables...")
    try:
        pool = get_pool()
        print(
            f"Oracle DB Connection Pool ready (min={pool.min}, max={pool.max}, busy={pool.busy})"
        )

        conn = get_connection()
        try:
            print("Connected to Oracle Database successfully via pool!")
            cursor = conn.cursor()
            try:
                cursor.execute("SELECT * FROM v$version WHERE rownum = 1")
                version = cursor.fetchone()
                print("Oracle DB Version:", version[0] if version else "Unknown")
            finally:
                cursor.close()
        finally:
            conn.close()

        init_tables()
        ensure_oracle_text_schema(backfill=True)
        print("Tables initialized successfully!")
    except Exception as e:
        print("Error connecting to or initializing Oracle DB:", str(e))
        sys.exit(1)
