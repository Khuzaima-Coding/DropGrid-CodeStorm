"""SQLite storage and hot-zone escalation logic for Paani Alert Triage."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "paani.db"

STATUS_OPEN = "OPEN"
STATUS_ESCALATED = "ESCALATED - HOT ZONE"
STATUS_RESOLVED = "RESOLVED"

# Approximate Karachi neighborhood coordinates (demo data).
AREAS: dict[str, tuple[float, float]] = {
    "Gulshan-e-Iqbal": (24.9207, 67.0971),
    "North Nazimabad": (24.9425, 67.0391),
    "Orangi Town": (24.9462, 66.9977),
    "Korangi": (24.8380, 67.1210),
    "Saddar": (24.8607, 67.0300),
    "Clifton": (24.8138, 67.0300),
    "DHA": (24.8043, 67.0644),
    "Gulistan-e-Jauhar": (24.9181, 67.1319),
    "PECHS": (24.8719, 67.0595),
    "Lyari": (24.8698, 66.9949),
    "Malir": (24.8934, 67.2063),
    "Federal B Area": (24.9277, 67.0650),
    "Shah Faisal Colony": (24.8774, 67.1476),
}

_AREA_LOOKUP = {name.lower(): name for name in AREAS}

_SEED_INCIDENTS: list[tuple[str, float, float, str, str, str]] = [
    ("Gulshan-e-Iqbal", 24.9207, 67.0971, "leakage", "high", "Burst main flooding the service road"),
    ("Gulshan-e-Iqbal", 24.9180, 67.0930, "shortage", "medium", "No water supply for three days"),
    ("North Nazimabad", 24.9425, 67.0391, "leakage", "medium", "Steady pipe leak near a market"),
    ("Orangi Town", 24.9462, 66.9977, "shortage", "high", "Block without water for a week"),
    ("Korangi", 24.8380, 67.1210, "flooding", "critical", "Sewage water entering homes"),
    ("Saddar", 24.8607, 67.0300, "flooding", "low", "Standing water after a drain blockage"),
]


def canonical_area(area: str) -> str | None:
    """Return the canonical AREAS key for an area name, or None if unknown."""
    if not area:
        return None
    return _AREA_LOOKUP.get(area.strip().lower())


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _recalculate_escalation(conn: sqlite3.Connection, area: str) -> None:
    """Set all non-resolved reports in `area` to ESCALATED if 2+ are open, else OPEN."""
    row = conn.execute(
        "SELECT COUNT(*) AS cnt FROM reports WHERE area = ? AND status != ?",
        (area, STATUS_RESOLVED),
    ).fetchone()
    open_count = int(row["cnt"]) if row else 0
    new_status = STATUS_ESCALATED if open_count >= 2 else STATUS_OPEN
    conn.execute(
        "UPDATE reports SET status = ? WHERE area = ? AND status != ?",
        (new_status, area, STATUS_RESOLVED),
    )


def init_db() -> None:
    """Create the reports table if it does not already exist."""
    with closing(_connect()) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    area TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lng REAL NOT NULL,
                    issue_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )


def add_report(
    area: str,
    lat: float,
    lng: float,
    issue_type: str,
    severity: str,
    summary: str,
) -> dict:
    """Insert a new report, apply hot-zone escalation, and return the stored row."""
    init_db()
    resolved_area = canonical_area(area) or area.strip()
    created_at = _utc_now_iso()

    with closing(_connect()) as conn:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO reports (area, lat, lng, issue_type, severity, summary, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_area,
                    float(lat),
                    float(lng),
                    issue_type,
                    severity,
                    summary,
                    STATUS_OPEN,
                    created_at,
                ),
            )
            report_id = cursor.lastrowid
            _recalculate_escalation(conn, resolved_area)
            row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()

    return dict(row)


def seed(reset: bool = False) -> None:
    """Seed the 6 demo incidents. If reset=False, only seeds an empty table."""
    init_db()
    with closing(_connect()) as conn:
        with conn:
            if reset:
                conn.execute("DELETE FROM reports")
                has_seq = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
                ).fetchone()
                if has_seq:
                    conn.execute("DELETE FROM sqlite_sequence WHERE name = 'reports'")
            else:
                count = conn.execute("SELECT COUNT(*) AS cnt FROM reports").fetchone()["cnt"]
                if count > 0:
                    return

    for area, lat, lng, issue_type, severity, summary in _SEED_INCIDENTS:
        add_report(area, lat, lng, issue_type, severity, summary)


def list_reports() -> list[dict]:
    """Return all reports ordered newest first."""
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT * FROM reports ORDER BY id DESC").fetchall()
    return [dict(row) for row in rows]


def update_report_status(report_id: int, status: str) -> dict | None:
    """Update a report's status and recalculate its area's escalation."""
    if status not in {STATUS_OPEN, STATUS_ESCALATED, STATUS_RESOLVED}:
        raise ValueError(f"Invalid status: {status}")

    init_db()
    with closing(_connect()) as conn:
        with conn:
            existing = conn.execute(
                "SELECT area FROM reports WHERE id = ?", (report_id,)
            ).fetchone()
            if not existing:
                return None
            conn.execute(
                "UPDATE reports SET status = ? WHERE id = ?", (status, report_id)
            )
            _recalculate_escalation(conn, existing["area"])
            row = conn.execute(
                "SELECT * FROM reports WHERE id = ?", (report_id,)
            ).fetchone()

    return dict(row) if row else None
