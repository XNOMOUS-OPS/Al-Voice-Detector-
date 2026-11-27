from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from backend.config import DB_PATH


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db(path: Path | str = DB_PATH) -> None:
    with connect(path) as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            sample_id TEXT,
            filename TEXT,
            source TEXT NOT NULL,
            ground_truth TEXT,
            prediction TEXT,
            score REAL,
            risk_state TEXT NOT NULL,
            model_name TEXT NOT NULL,
            model_revision TEXT NOT NULL,
            latency_ms REAL,
            verification_status TEXT,
            action_status TEXT,
            error TEXT,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS actions (
            action_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            sample_id TEXT,
            amount_label TEXT NOT NULL,
            risk_state TEXT NOT NULL,
            status TEXT NOT NULL,
            verified_at TEXT
        );
        CREATE TABLE IF NOT EXISTS verification_challenges (
            challenge_id TEXT PRIMARY KEY,
            action_id TEXT NOT NULL REFERENCES actions(action_id),
            code_sha256 TEXT NOT NULL,
            expires_at REAL NOT NULL,
            used INTEGER NOT NULL DEFAULT 0
        );
        """)


def log_event(record: dict[str, Any], path: Path | str = DB_PATH) -> int:
    init_db(path)
    columns = [
        "created_at", "sample_id", "filename", "source", "ground_truth", "prediction",
        "score", "risk_state", "model_name", "model_revision", "latency_ms",
        "verification_status", "action_status", "error", "metadata_json",
    ]
    values = [record.get(k) for k in columns]
    values[0] = values[0] or utc_now()
    values[-1] = json.dumps(record.get("metadata", {}), ensure_ascii=False)
    with connect(path) as con:
        cur = con.execute(
            f"INSERT INTO events ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
            values,
        )
        return int(cur.lastrowid)


def list_events(limit: int = 100, path: Path | str = DB_PATH) -> list[dict]:
    init_db(path)
    with connect(path) as con:
        rows = con.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
        result.append(item)
    return result


def event_counts(path: Path | str = DB_PATH) -> dict[str, int]:
    init_db(path)
    with connect(path) as con:
        total = con.execute("SELECT COUNT(*) FROM events WHERE error IS NULL").fetchone()[0]
        suspicious = con.execute("SELECT COUNT(*) FROM events WHERE risk_state='suspicious'").fetchone()[0]
        uncertain = con.execute("SELECT COUNT(*) FROM events WHERE risk_state='inconclusive'").fetchone()[0]
        bonafide = con.execute("SELECT COUNT(*) FROM events WHERE prediction='bonafide'").fetchone()[0]
    return {"total_analyzed": int(total), "potential_spoof_alerts": int(suspicious), "uncertain": int(uncertain), "bonafide_predictions": int(bonafide)}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
