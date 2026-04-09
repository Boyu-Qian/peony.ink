"""
SQLite storage for experiment results.
Schema: one row per (pair, judge) observation.
"""

import sqlite3
import json
import time
from pathlib import Path
from generators import Pair

DB_PATH = Path(__file__).parent / "results.db"


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                ts            INTEGER NOT NULL,
                query         TEXT NOT NULL,
                variable      TEXT NOT NULL,
                a_value       TEXT NOT NULL,
                b_value       TEXT NOT NULL,
                variant_a     TEXT NOT NULL,
                variant_b     TEXT NOT NULL,
                judge_model   TEXT NOT NULL,
                winner        TEXT NOT NULL,   -- A, B, tie, split, error
                confidence    INTEGER,
                reasoning     TEXT,
                consensus     TEXT,
                variables_json TEXT,           -- JSON: [{"var": "...", "b_enhanced": bool}, ...]
                judge_type    TEXT DEFAULT 'preference',  -- preference | behavioral
                pair_index    INTEGER          -- 0-based index within the run, for resume
            )
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_variable ON experiments(variable)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_judge ON experiments(judge_model)")

        # Migrate older DBs that lack the new columns
        for col, definition in [
            ("variables_json", "TEXT"),
            ("judge_type",     "TEXT DEFAULT 'preference'"),
            ("enhanced_in_b",  "INTEGER DEFAULT 1"),
            ("pair_index",     "INTEGER"),
        ]:
            try:
                con.execute(f"ALTER TABLE experiments ADD COLUMN {col} {definition}")
            except sqlite3.OperationalError:
                pass  # column already exists

        # Index on judge_type created after migration to ensure column exists
        con.execute("CREATE INDEX IF NOT EXISTS idx_judge_type ON experiments(judge_type)")


def get_last_pair_index() -> int:
    """Return the highest pair_index saved so far, or -1 if none."""
    with _conn() as con:
        row = con.execute(
            "SELECT MAX(pair_index) FROM experiments WHERE pair_index IS NOT NULL"
        ).fetchone()
    val = row[0]
    return val if val is not None else -1


def save_result(pair: Pair, judge_results: dict, pair_index: int = None):
    """
    judge_results shape (from judge_pair):
      {
        "chatgpt":            {winner, confidence, reasoning, model},
        "gemini":             {winner, confidence, reasoning, model},
        "chatgpt_behavioral": {winner, confidence, reasoning, model},   # optional
        "gemini_behavioral":  {winner, confidence, reasoning, model},   # optional
        "consensus": "A"|"B"|"tie"|"split"|"error",
        "judge_mode": "preference"|"behavioral"|"both"
      }
    """
    ts = int(time.time())
    consensus = judge_results.get("consensus", "")
    variables_json_str = json.dumps(pair.variables_json) if pair.variables_json else None

    # Determine if B holds the enhanced version (needed for correct win-rate aggregation)
    from generators import ENHANCED_B_VALUES
    if pair.variables_json:
        enhanced_in_b = int(pair.variables_json[0].get("b_enhanced", True))
    else:
        enhanced_in_b = int(pair.b_value == ENHANCED_B_VALUES.get(pair.variable, pair.b_value))

    rows = []
    judge_keys = {
        "chatgpt":            "preference",
        "gemini":             "preference",
        "chatgpt_behavioral": "behavioral",
        "gemini_behavioral":  "behavioral",
        "rag":                "rag",
    }
    for judge_key, judge_type in judge_keys.items():
        jdata = judge_results.get(judge_key)
        if jdata is None:
            continue
        rows.append((
            ts,
            pair.query,
            pair.variable,
            pair.a_value,
            pair.b_value,
            pair.variant_a,
            pair.variant_b,
            jdata.get("model", judge_key),
            jdata.get("winner", "error"),
            jdata.get("confidence"),
            jdata.get("reasoning"),
            consensus,
            variables_json_str,
            judge_type,
            enhanced_in_b,
            pair_index,
        ))

    with _conn() as con:
        con.executemany("""
            INSERT INTO experiments
              (ts, query, variable, a_value, b_value, variant_a, variant_b,
               judge_model, winner, confidence, reasoning, consensus,
               variables_json, judge_type, enhanced_in_b, pair_index)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, rows)


def get_summary(judge_type: str = "preference") -> list[dict]:
    """
    Per-variable win-rate summary, correctly normalized for the A/B flip.
    enhanced_wins = times the enhanced variant won, regardless of whether it was in A or B.
    """
    with _conn() as con:
        rows = con.execute("""
            SELECT
                variable,
                COUNT(*) as trials,
                SUM(CASE
                    WHEN enhanced_in_b = 1 AND winner = 'B' THEN 1
                    WHEN enhanced_in_b = 0 AND winner = 'A' THEN 1
                    ELSE 0
                END) as enhanced_wins,
                SUM(CASE
                    WHEN enhanced_in_b = 1 AND winner = 'A' THEN 1
                    WHEN enhanced_in_b = 0 AND winner = 'B' THEN 1
                    ELSE 0
                END) as baseline_wins,
                SUM(CASE WHEN winner = 'tie' THEN 1 ELSE 0 END) as ties,
                ROUND(AVG(confidence), 2) as avg_confidence
            FROM experiments
            WHERE winner NOT IN ('error', 'split')
              AND judge_type = ?
              AND variable NOT IN ('multi', 'brand_selection')
            GROUP BY variable
            ORDER BY variable
        """, (judge_type,)).fetchall()
    return [dict(r) for r in rows]


def get_regression_data(judge_type: str = "preference") -> list[dict]:
    """
    Return rows with winner and variables_json for logistic regression.
    Excludes ties, errors, and split decisions.
    """
    with _conn() as con:
        rows = con.execute("""
            SELECT variable, a_value, b_value, variables_json, winner, confidence, judge_model
            FROM experiments
            WHERE winner IN ('A', 'B')
              AND judge_type = ?
        """, (judge_type,)).fetchall()
    return [dict(r) for r in rows]


def get_all() -> list[dict]:
    with _conn() as con:
        rows = con.execute("SELECT * FROM experiments ORDER BY ts DESC").fetchall()
    return [dict(r) for r in rows]
