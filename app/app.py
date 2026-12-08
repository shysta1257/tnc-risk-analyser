"""Web app: paste or upload a policy, get flagged clauses and a risk score.

Flask serves a small vanilla-JS page and a JSON API. Each analysis is stored in
SQLite (data/history.db, not committed) so past results can be reopened.

Usage (from the repo root):
    python -m app.app            # then open http://127.0.0.1:5050
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, abort, g, jsonify, request, send_from_directory

from src.analyze import Analyser

DB = Path("data/history.db")
MAX_CHARS = 200_000
STATIC = Path(__file__).parent / "static"

app = Flask(__name__, static_folder=None)
_analyser = None


def analyser() -> Analyser:
    global _analyser
    if _analyser is None:
        _analyser = Analyser()
    return _analyser


def db() -> sqlite3.Connection:
    if "db" not in g:
        DB.parent.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
        g.db.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY, created TEXT, title TEXT, score INTEGER,
            level TEXT, text TEXT, result TEXT)""")
    return g.db


@app.teardown_appcontext
def close_db(_):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:name>")
def static_file(name):
    return send_from_directory(STATIC, name)


@app.post("/api/analyse")
def analyse():
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify(error="Paste or upload some policy text first."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"Text is too long (limit {MAX_CHARS:,} characters)."), 400
    result = analyser().analyse(text, explain=bool(body.get("explain", True)))
    title = (body.get("title") or text.split("\n", 1)[0])[:80]
    cur = db().execute(
        "INSERT INTO analyses (created, title, score, level, text, result) VALUES (?,?,?,?,?,?)",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), title,
         result["risk_score"], result["risk_level"], text, json.dumps(result)))
    db().commit()
    return jsonify(id=cur.lastrowid, text=text, **result)


@app.get("/api/history")
def history():
    rows = db().execute("SELECT id, created, title, score, level FROM analyses ORDER BY id DESC LIMIT 50")
    return jsonify([dict(r) for r in rows])


@app.get("/api/history/<int:item_id>")
def history_item(item_id):
    row = db().execute("SELECT * FROM analyses WHERE id = ?", (item_id,)).fetchone()
    if row is None:
        abort(404)
    return jsonify(id=row["id"], text=row["text"], **json.loads(row["result"]))


@app.delete("/api/history/<int:item_id>")
def delete_item(item_id):
    db().execute("DELETE FROM analyses WHERE id = ?", (item_id,))
    db().commit()
    return "", 204


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 5050)))
