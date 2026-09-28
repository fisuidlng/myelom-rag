"""Audit trail interakcí s asistentem (SQLite).

Auditovatelné logy jsou v této doméně součástí ochrany odpovědnosti,
ne volitelná funkce — proto se loguje každá interakce bez ohledu na to, jestli
k ní uživatel dá zpětnou vazbu.

Modul záměrně neimportuje Streamlit, aby šel použít i z evaluačního skriptu.
Spojení se otevírá krátkodobě pro každou operaci a nikde se nedrží: Streamlit
spouští rerunny v různých vláknech a sdílené sqlite3 spojení by spadlo na
`check_same_thread`. Otevření souborové SQLite je levné, takže to nevadí.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/logs.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp            TEXT    NOT NULL,
    query                TEXT    NOT NULL,
    query_type           TEXT,
    answer               TEXT,
    groundedness_result  TEXT,
    feedback             TEXT,
    feedback_comment     TEXT
)
"""


def _connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)


def init_db(db_path: Path | str = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(SCHEMA)


def log_interaction(
    query: str,
    query_type: str,
    answer: str,
    groundedness_result: str,
    db_path: Path | str = DB_PATH,
) -> int:
    """Zapíše interakci a vrátí id řádku, přes které se pak doplňuje zpětná vazba."""
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO interactions "
            "(timestamp, query, query_type, answer, groundedness_result) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                query,
                query_type,
                answer,
                groundedness_result,
            ),
        )
        if cur.lastrowid is None:
            raise RuntimeError("SQLite nevrátil id vloženého řádku interakce.")
        return cur.lastrowid


def save_feedback(
    interaction_id: int,
    feedback: str | None = None,
    comment: str | None = None,
    db_path: Path | str = DB_PATH,
) -> None:
    """Doplní zpětnou vazbu do existujícího řádku — nezakládá nový záznam.

    Aktualizují se jen předané hodnoty, aby samotný komentář nepřepsal palec
    (a naopak), když je uživatel odešle zvlášť.
    """
    updates = {k: v for k, v in (("feedback", feedback), ("feedback_comment", comment))
               if v is not None}
    if not updates:
        return

    assignments = ", ".join(f"{column} = ?" for column in updates)
    with _connect(db_path) as conn:
        conn.execute(
            f"UPDATE interactions SET {assignments} WHERE id = ?",
            (*updates.values(), interaction_id),
        )
