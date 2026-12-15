"""
Autopsy Database Manager & Persistent Memory Storage (ANT_FOREX)
================================================================
Stores individual trade loss forensics, failure pattern clusters,
and policy recommendation queues with strict Human-in-the-Loop governance.

GOVERNANCE DIRECTIVE:
No parameter, config file, or trading policy is ever changed autonomously.
All recommended changes are stored with status 'PENDING_APPROVAL' until
explicitly approved by the user via Streamlit or CLI.
"""

import sqlite3
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime, timezone

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "forex_params.db"


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_autopsy_tables():
    """Initializes tables for trade autopsies and pending human approvals."""
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS trade_autopsies (
        autopsy_id TEXT PRIMARY KEY,
        ticket INTEGER NOT NULL,
        position_id INTEGER NOT NULL,
        symbol TEXT NOT NULL,
        engine TEXT NOT NULL,
        open_time TEXT NOT NULL,
        close_time TEXT NOT NULL,
        side TEXT NOT NULL,
        volume REAL,
        entry_price REAL,
        exit_price REAL,
        sl_price REAL,
        tp_price REAL,
        pnl_usd REAL,
        pnl_pips REAL,
        r_multiple REAL,
        bars_held INTEGER,
        exit_reason TEXT,
        slippage_pips REAL,
        spread_at_entry REAL,
        spread_at_exit REAL,
        m1_prob_entry REAL,
        m3_gate_entry REAL,
        hour_utc INTEGER,
        session TEXT,
        failure_classification TEXT,
        diagnostic_summary TEXT,
        external_context TEXT,
        pattern_cluster TEXT,
        created_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS autopsy_policy_recommendations (
        rec_id TEXT PRIMARY KEY,
        autopsy_id TEXT,
        symbol TEXT NOT NULL,
        engine TEXT NOT NULL,
        title TEXT NOT NULL,
        issue_detected TEXT NOT NULL,
        proposed_change_json TEXT NOT NULL,
        current_value_json TEXT NOT NULL,
        rationale TEXT NOT NULL,
        status TEXT DEFAULT 'PENDING_APPROVAL',
        created_at TEXT NOT NULL,
        reviewed_at TEXT,
        reviewed_by TEXT
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS failure_pattern_clusters (
        cluster_id TEXT PRIMARY KEY,
        symbol TEXT NOT NULL,
        pattern_name TEXT NOT NULL,
        frequency_count INTEGER DEFAULT 1,
        total_loss_r REAL DEFAULT 0.0,
        first_detected TEXT,
        last_detected TEXT,
        mitigation_status TEXT DEFAULT 'ACTIVE',
        mitigation_notes TEXT
    );
    """)

    conn.commit()
    conn.close()


def insert_trade_autopsy(data: Dict[str, Any]) -> str:
    """Inserts a structured trade autopsy record."""
    init_autopsy_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    autopsy_id = data.get("autopsy_id", f"AUTOPSY_{data.get('position_id', data.get('ticket'))}_{int(datetime.now().timestamp())}")
    now_iso = datetime.now(timezone.utc).isoformat()

    cur.execute("""
    INSERT OR REPLACE INTO trade_autopsies (
        autopsy_id, ticket, position_id, symbol, engine, open_time, close_time,
        side, volume, entry_price, exit_price, sl_price, tp_price, pnl_usd,
        pnl_pips, r_multiple, bars_held, exit_reason, slippage_pips, spread_at_entry,
        spread_at_exit, m1_prob_entry, m3_gate_entry, hour_utc, session,
        failure_classification, diagnostic_summary, external_context, pattern_cluster, created_at
    ) VALUES (
        ?, ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?
    )
    """, (
        autopsy_id,
        data.get("ticket", 0),
        data.get("position_id", data.get("ticket", 0)),
        data.get("symbol", "UNKNOWN"),
        data.get("engine", "Core Momentum"),
        str(data.get("open_time", "")),
        str(data.get("close_time", "")),
        data.get("side", "BUY"),
        data.get("volume", 0.0),
        data.get("entry_price", 0.0),
        data.get("exit_price", 0.0),
        data.get("sl_price", 0.0),
        data.get("tp_price", 0.0),
        data.get("pnl_usd", 0.0),
        data.get("pnl_pips", 0.0),
        data.get("r_multiple", 0.0),
        data.get("bars_held", 0),
        data.get("exit_reason", "SL"),
        data.get("slippage_pips", 0.0),
        data.get("spread_at_entry", 0.0),
        data.get("spread_at_exit", 0.0),
        data.get("m1_prob_entry", 0.5),
        data.get("m3_gate_entry", 0.5),
        data.get("hour_utc", 0),
        data.get("session", "London"),
        data.get("failure_classification", "STATISTICAL_STOP"),
        data.get("diagnostic_summary", ""),
        data.get("external_context", ""),
        data.get("pattern_cluster", ""),
        now_iso
    ))

    conn.commit()
    conn.close()
    return autopsy_id


def insert_policy_recommendation(rec: Dict[str, Any]) -> str:
    """Logs a proposed parameter/shield adjustment into the pending approval queue."""
    init_autopsy_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    rec_id = rec.get("rec_id", f"REC_{rec.get('symbol')}_{int(datetime.now().timestamp())}")
    now_iso = datetime.now(timezone.utc).isoformat()

    cur.execute("""
    INSERT OR REPLACE INTO autopsy_policy_recommendations (
        rec_id, autopsy_id, symbol, engine, title, issue_detected,
        proposed_change_json, current_value_json, rationale, status, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING_APPROVAL', ?)
    """, (
        rec_id,
        rec.get("autopsy_id", ""),
        rec.get("symbol", ""),
        rec.get("engine", ""),
        rec.get("title", "Proposed Risk Envelope Tuning"),
        rec.get("issue_detected", ""),
        json.dumps(rec.get("proposed_change", {})) if isinstance(rec.get("proposed_change"), dict) else str(rec.get("proposed_change")),
        json.dumps(rec.get("current_value", {})) if isinstance(rec.get("current_value"), dict) else str(rec.get("current_value")),
        rec.get("rationale", ""),
        now_iso
    ))

    conn.commit()
    conn.close()
    return rec_id


def get_pending_recommendations() -> List[Dict[str, Any]]:
    """Fetches all recommendations awaiting human approval."""
    init_autopsy_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM autopsy_policy_recommendations WHERE status = 'PENDING_APPROVAL' ORDER BY created_at DESC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def approve_recommendation(rec_id: str, reviewed_by: str = "USER") -> bool:
    """
    Applies an approved recommendation by updating forex_params.db / dual_config.json
    and recording the approval timestamp.
    """
    init_autopsy_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("SELECT * FROM autopsy_policy_recommendations WHERE rec_id = ?", (rec_id,))
    row = cur.fetchone()
    if not row:
        conn.close()
        return False

    rec = dict(row)
    now_iso = datetime.now(timezone.utc).isoformat()

    try:
        proposed_dict = json.loads(rec["proposed_change_json"])
    except Exception:
        proposed_dict = {}

    symbol = rec["symbol"].upper()
    engine = rec["engine"]

    # 1. Update forex_params.db pair_parameters if matching keys exist
    try:
        from data.db_manager import get_pair_parameters, save_pair_parameters
        db_p = get_pair_parameters(symbol)
        if db_p and proposed_dict:
            for k, v in proposed_dict.items():
                k_clean = k.lower()
                if k_clean in db_p:
                    db_p[k_clean] = v
            save_pair_parameters(symbol, db_p)
    except Exception as e:
        print(f"[Warning] Failed updating forex_params.db: {e}")

    # 2. Update dual_config.json if applicable
    cfg_path = PROJECT_ROOT / "trading" / "dual_config.json"
    if cfg_path.exists() and proposed_dict:
        try:
            with open(cfg_path, "r") as f:
                d_cfg = json.load(f)
            if symbol in d_cfg and engine in d_cfg[symbol]:
                for k, v in proposed_dict.items():
                    d_cfg[symbol][engine][k] = v
            elif symbol in d_cfg:
                for k, v in proposed_dict.items():
                    d_cfg[symbol][k] = v
            with open(cfg_path, "w") as f:
                json.dump(d_cfg, f, indent=2)
        except Exception as e:
            print(f"[Warning] Failed updating dual_config.json: {e}")

    # 3. Mark recommendation as APPROVED
    cur.execute("""
    UPDATE autopsy_policy_recommendations 
    SET status = 'APPROVED', reviewed_at = ?, reviewed_by = ?
    WHERE rec_id = ?
    """, (now_iso, reviewed_by, rec_id))

    conn.commit()
    conn.close()
    return True


def reject_recommendation(rec_id: str, reviewed_by: str = "USER") -> bool:
    """Marks a recommendation as REJECTED without modifying any settings."""
    init_autopsy_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    now_iso = datetime.now(timezone.utc).isoformat()

    cur.execute("""
    UPDATE autopsy_policy_recommendations 
    SET status = 'REJECTED', reviewed_at = ?, reviewed_by = ?
    WHERE rec_id = ?
    """, (now_iso, reviewed_by, rec_id))

    conn.commit()
    conn.close()
    return True


def get_recent_autopsies(limit: int = 50, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves recent trade autopsies with optional symbol filter."""
    init_autopsy_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    if symbol:
        cur.execute("SELECT * FROM trade_autopsies WHERE symbol = ? ORDER BY close_time DESC LIMIT ?", (symbol.upper(), limit))
    else:
        cur.execute("SELECT * FROM trade_autopsies ORDER BY close_time DESC LIMIT ?", (limit,))

    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_autopsy_summary_stats() -> Dict[str, Any]:
    """Computes aggregate loss breakdown by failure mode, session, and slippage."""
    init_autopsy_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*), SUM(pnl_usd), SUM(r_multiple), AVG(slippage_pips) FROM trade_autopsies")
    row = cur.fetchone()
    total_count = row[0] or 0
    total_loss_usd = row[1] or 0.0
    total_loss_r = row[2] or 0.0
    avg_slippage = row[3] or 0.0

    # Failure mode distribution
    cur.execute("""
    SELECT failure_classification, COUNT(*), SUM(r_multiple) 
    FROM trade_autopsies 
    GROUP BY failure_classification 
    ORDER BY COUNT(*) DESC
    """)
    failure_breakdown = [{"cause": r[0], "count": r[1], "loss_r": round(r[2] or 0.0, 2)} for r in cur.fetchall()]

    # Session distribution
    cur.execute("""
    SELECT session, COUNT(*), SUM(r_multiple) 
    FROM trade_autopsies 
    GROUP BY session 
    ORDER BY COUNT(*) DESC
    """)
    session_breakdown = [{"session": r[0], "count": r[1], "loss_r": round(r[2] or 0.0, 2)} for r in cur.fetchall()]

    # Symbol breakdown
    cur.execute("""
    SELECT symbol, COUNT(*), SUM(pnl_usd), SUM(r_multiple) 
    FROM trade_autopsies 
    GROUP BY symbol 
    ORDER BY COUNT(*) DESC
    """)
    symbol_breakdown = [{"symbol": r[0], "count": r[1], "pnl_usd": round(r[2] or 0.0, 2), "loss_r": round(r[3] or 0.0, 2)} for r in cur.fetchall()]

    conn.close()
    return {
        "total_autopsies": total_count,
        "total_loss_usd": round(total_loss_usd, 2),
        "total_loss_r": round(total_loss_r, 2),
        "avg_slippage_pips": round(avg_slippage, 2),
        "failure_breakdown": failure_breakdown,
        "session_breakdown": session_breakdown,
        "symbol_breakdown": symbol_breakdown
    }


def upsert_failure_cluster(
    cluster_id: str,
    symbol: str,
    pattern_name: str,
    frequency_count: int,
    total_loss_r: float,
    first_detected: Optional[str] = None,
    last_detected: Optional[str] = None,
    mitigation_status: str = "ACTIVE",
    mitigation_notes: str = ""
):
    """Inserts or updates a failure pattern cluster."""
    init_autopsy_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO failure_pattern_clusters (
        cluster_id, symbol, pattern_name, frequency_count, total_loss_r,
        first_detected, last_detected, mitigation_status, mitigation_notes
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(cluster_id) DO UPDATE SET
        frequency_count = excluded.frequency_count,
        total_loss_r = excluded.total_loss_r,
        last_detected = excluded.last_detected,
        mitigation_status = excluded.mitigation_status,
        mitigation_notes = excluded.mitigation_notes
    """, (
        cluster_id, symbol, pattern_name, frequency_count, total_loss_r,
        first_detected, last_detected, mitigation_status, mitigation_notes
    ))
    conn.commit()
    conn.close()


def get_failure_clusters() -> List[Dict[str, Any]]:
    """Fetches all failure pattern clusters sorted by total R loss."""
    init_autopsy_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM failure_pattern_clusters ORDER BY total_loss_r DESC, frequency_count DESC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


if __name__ == "__main__":
    init_autopsy_tables()
    print("✅ Autopsy database initialized successfully.")
    stats = get_autopsy_summary_stats()
    print("Current Autopsy Memory Summary:", stats)
