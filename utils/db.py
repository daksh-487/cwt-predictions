"""
utils.db — SQLite persistence layer for CWT Predictions.

Manages a ``predictions`` table and exposes simple CRUD helpers.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.logger import get_logger

log = get_logger("DBManager")


class DBManager:
    """Thin wrapper around SQLite for the predictions table."""

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------
    _CREATE_TABLE = """
    CREATE TABLE IF NOT EXISTS predictions (
        id                        INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp                 TEXT    NOT NULL,
        asset                     TEXT    NOT NULL,
        timeframe                 TEXT    NOT NULL,
        kronos_prob_up            REAL,
        market_implied_prob       REAL,
        kelly_fraction            REAL,
        recommended_bet_direction TEXT,
        outcome                   TEXT,
        created_at                TEXT    NOT NULL DEFAULT (datetime('now'))
    );
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def _init_db(self) -> None:
        conn = self._get_conn()
        conn.execute(self._CREATE_TABLE)
        conn.commit()
        log.info("Database initialised at {path}", path=self.db_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def insert_prediction(
        self,
        asset: str,
        timeframe: str,
        kronos_prob_up: float,
        market_implied_prob: float,
        kelly_fraction: float,
        recommended_bet_direction: str,
        outcome: Optional[str] = None,
    ) -> int:
        """Insert a new prediction row and return its ``id``."""
        now = datetime.now(timezone.utc).isoformat()
        conn = self._get_conn()
        cursor = conn.execute(
            """
            INSERT INTO predictions
                (timestamp, asset, timeframe, kronos_prob_up,
                 market_implied_prob, kelly_fraction,
                 recommended_bet_direction, outcome, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                asset,
                timeframe,
                kronos_prob_up,
                market_implied_prob,
                kelly_fraction,
                recommended_bet_direction,
                outcome,
                now,
            ),
        )
        conn.commit()
        row_id = cursor.lastrowid
        log.info(
            "Inserted prediction #{id} — {asset} ({tf})",
            id=row_id,
            asset=asset,
            tf=timeframe,
        )
        return row_id  # type: ignore[return-value]

    def update_outcome(self, prediction_id: int, outcome: str) -> None:
        """Set the ``outcome`` column for a given prediction."""
        conn = self._get_conn()
        conn.execute(
            "UPDATE predictions SET outcome = ? WHERE id = ?",
            (outcome, prediction_id),
        )
        conn.commit()
        log.info(
            "Updated outcome for prediction #{id} → {outcome}",
            id=prediction_id,
            outcome=outcome,
        )

    def get_recent_predictions(self, n: int = 100) -> List[Dict[str, Any]]:
        """Return the *n* most recent predictions as a list of dicts."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (n,)
        ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "DBManager":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
