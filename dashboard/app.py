"""
dashboard.app — Glassmorphic FastAPI dashboard with live HTML UI.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Dict, List
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from utils.logger import get_logger

log = get_logger("Dashboard")
app = FastAPI(title="CWT Predictions Dashboard", version="1.0.0")

_DEFAULT_DB = str(Path(__file__).resolve().parent.parent / "data" / "cwt_predictions.db")

def _get_db_path() -> str:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    return os.getenv("DATABASE_PATH", _DEFAULT_DB)

def _get_db():
    from utils.db import DBManager
    return DBManager(_get_db_path())

@app.get("/health")
async def health_check() -> Dict[str, str]:
    return {"status": "ok"}

@app.get("/api/predictions")
async def recent_predictions(n: int = 100) -> List[Dict[str, Any]]:
    try:
        db = _get_db()
        try: rows = db.get_recent_predictions(n)
        finally: db.close()
        return rows
    except Exception as exc:
        log.warning("Could not load predictions: {err}", err=str(exc))
        return []

@app.get("/api/predictions/{prediction_id}")
async def get_prediction(prediction_id: int) -> JSONResponse:
    try:
        db = _get_db()
        try:
            rows = db.get_recent_predictions(9999)
            match = [r for r in rows if r["id"] == prediction_id]
        finally: db.close()
        if not match: return JSONResponse(status_code=404, content={"detail": "Not found"})
        return JSONResponse(content=match[0])
    except Exception as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

@app.get("/api/stats")
async def pipeline_stats() -> Dict[str, Any]:
    try:
        db = _get_db()
        try: rows = db.get_recent_predictions(500)
        finally: db.close()
    except Exception:
        rows = []
    total = len(rows)
    up = sum(1 for r in rows if r.get("recommended_bet_direction") == "UP")
    down = sum(1 for r in rows if r.get("recommended_bet_direction") == "DOWN")
    no_edge = sum(1 for r in rows if r.get("recommended_bet_direction") == "NO_EDGE")
    evald = sum(1 for r in rows if r.get("outcome") is not None)
    return {"total_predictions": total, "up_signals": up, "down_signals": down,
            "no_edge": no_edge, "evaluated": evald,
            "assets": list({r.get("asset","?") for r in rows})}

@app.get("/", response_class=HTMLResponse)
async def dashboard_home() -> HTMLResponse:
    return HTMLResponse(content=_HTML)

_HTML = open(Path(__file__).parent / "index.html", encoding="utf-8").read() if (Path(__file__).parent / "index.html").exists() else "<h1>Missing index.html</h1>"

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
