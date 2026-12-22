
import sqlite3

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "sentify.db"
)


# ==========================================
# DATABASE CONNECTION
# ==========================================

def connect():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        DB_PATH,
        timeout=10
    )

    conn.row_factory = sqlite3.Row

    return conn


# ==========================================
# INITIALIZE DATABASE
# ==========================================

def init_db():

    with closing(connect()) as conn, conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                created_at TEXT NOT NULL,

                review TEXT NOT NULL,

                sentiment TEXT NOT NULL,

                confidence REAL NOT NULL,

                model TEXT NOT NULL

            )
        """)


# ==========================================
# SAVE PREDICTION
# ==========================================

def save_prediction(
    review,
    sentiment,
    confidence,
    model
):

    init_db()

    with closing(connect()) as conn, conn:

        cursor = conn.execute("""

            INSERT INTO predictions
            (
                created_at,
                review,
                sentiment,
                confidence,
                model
            )

            VALUES (?, ?, ?, ?, ?)

        """, (

            datetime.now(
                timezone.utc
            ).isoformat(timespec="seconds"),

            review,

            sentiment,

            float(confidence),

            model

        ))

        return cursor.lastrowid


# ==========================================
# RETRIEVE PREDICTION HISTORY
# ==========================================

def get_history():

    init_db()

    with closing(connect()) as conn:

        return [

            dict(row)

            for row in conn.execute("""

                SELECT * FROM predictions

                ORDER BY id DESC

            """)

        ]


# ==========================================
# DELETE PREDICTION
# ==========================================

def delete_prediction(record_id):

    init_db()

    with closing(connect()) as conn, conn:

        return conn.execute(

            "DELETE FROM predictions WHERE id = ?",

            (int(record_id),)

        ).rowcount


# ==========================================
# TEST DATABASE
# ==========================================

if __name__ == "__main__":

    init_db()

    print("Database ready:", DB_PATH)

    print(
        "Saved predictions:",
        len(get_history())
    )
