"""Store finished analyses locally. Partial runs are not written."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import Iterator

from config import get_settings
from models.schemas import AnalysisReport

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    input_url TEXT NOT NULL,
    final_url TEXT,
    company_name TEXT,
    industry TEXT,
    model TEXT,
    schema_version INTEGER NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses (id DESC);
"""


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    settings = get_settings()
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(settings.database_path)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript(_SCHEMA)
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def save_report(report: AnalysisReport) -> int:
    payload = report.model_dump(mode="json")
    with _connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO analyses (
                created_at, input_url, final_url, company_name, industry,
                model, schema_version, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.created_at,
                report.input_url,
                report.extraction.final_url,
                report.analysis.company_name.text,
                report.analysis.industry.text,
                report.model,
                report.schema_version,
                json.dumps(payload),
            ),
        )
        return int(cursor.lastrowid)


def list_analyses(limit: int = 30) -> list[dict[str, str | int]]:
    with _connection() as connection:
        rows = connection.execute(
            """
            SELECT id, created_at, input_url, company_name, industry
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_report(analysis_id: int) -> AnalysisReport | None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT payload_json FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
    if row is None:
        return None
    return AnalysisReport.model_validate(json.loads(row["payload_json"]))


def delete_analysis(analysis_id: int) -> bool:
    """Delete an analysis report from the SQLite database."""
    with _connection() as connection:
        cursor = connection.execute(
            "DELETE FROM analyses WHERE id = ?",
            (analysis_id,),
        )
        return cursor.rowcount > 0
