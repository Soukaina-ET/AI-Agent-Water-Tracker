import sqlite3
from datetime import datetime

DB_NAME = "water_tracker.db"


def _get_connection():
    return sqlite3.connect(DB_NAME)


def create_tables():
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS water_intake (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            intake_ml INTEGER,
            date TEXT,
            created_at TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def migrate_schema():
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(water_intake)")
    columns = {row[1] for row in cursor.fetchall()}

    if "created_at" not in columns:
        cursor.execute("ALTER TABLE water_intake ADD COLUMN created_at TEXT")
        cursor.execute(
            """
            UPDATE water_intake
            SET created_at = date || 'T12:00:00'
            WHERE created_at IS NULL
            """
        )
        conn.commit()

    conn.close()


def log_intake(user_id, intake_ml):
    conn = _get_connection()
    cursor = conn.cursor()
    now = datetime.now()
    date_today = now.strftime("%Y-%m-%d")
    created_at = now.strftime("%Y-%m-%dT%H:%M:%S")
    cursor.execute(
        "INSERT INTO water_intake (user_id, intake_ml, date, created_at) VALUES (?, ?, ?, ?)",
        (user_id, intake_ml, date_today, created_at),
    )
    conn.commit()
    conn.close()


def get_intake_history(user_id):
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT intake_ml, date, created_at
        FROM water_intake
        WHERE user_id = ?
        ORDER BY created_at DESC, id DESC
        """,
        (user_id,),
    )
    records = cursor.fetchall()
    conn.close()
    return records


def get_today_intake_summary(user_id):
    conn = _get_connection()
    cursor = conn.cursor()
    today = datetime.now().strftime("%Y-%m-%d")
    cursor.execute(
        """
        SELECT
            COALESCE(SUM(intake_ml), 0),
            COUNT(*),
            MAX(created_at)
        FROM water_intake
        WHERE user_id = ? AND date = ?
        """,
        (user_id, today),
    )
    total_ml, entry_count, last_logged_at = cursor.fetchone()
    conn.close()
    return {
        "date": today,
        "total_ml": int(total_ml or 0),
        "entry_count": int(entry_count or 0),
        "last_logged_at": last_logged_at,
    }


create_tables()
migrate_schema()
