"""
Feature Lab Database & Quantitative Research Memory (ANT_FOREX)
==============================================================
Persistent storage for autonomous feature hypotheses, walk-forward
experiments, SHAP attribution metrics, and staged feature proposals.

STRICT GOVERNANCE DIRECTIVE:
Zero autonomous alterations to production models, databases, or trading
parameters. All candidate features sit in 'PENDING_APPROVAL' state.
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


def init_feature_lab_tables():
    """Initializes tables for autonomous feature experiments and SHAP attribution tracking."""
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS feature_hypotheses (
        hypothesis_id TEXT PRIMARY KEY,
        symbol TEXT NOT NULL,
        category TEXT NOT NULL,
        title TEXT NOT NULL,
        mathematical_formula TEXT NOT NULL,
        rationale TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS feature_experiments (
        experiment_id TEXT PRIMARY KEY,
        hypothesis_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        feature_name TEXT NOT NULL,
        target_model TEXT NOT NULL,
        train_window TEXT,
        oos_window TEXT,
        baseline_auc REAL,
        candidate_auc REAL,
        auc_lift REAL,
        baseline_sharpe REAL,
        candidate_sharpe REAL,
        mean_shap_value REAL,
        shap_rank INTEGER,
        shap_regime_stability TEXT,
        directional_correlation REAL,
        leakage_audit TEXT DEFAULT 'PASSED_STRICT_CAUSAL',
        artifact_path TEXT,
        created_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS feature_production_proposals (
        proposal_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        target_model TEXT NOT NULL,
        feature_name TEXT NOT NULL,
        title TEXT NOT NULL,
        expected_auc_lift REAL,
        mean_shap_attribution REAL,
        formula_code TEXT NOT NULL,
        empirical_rationale TEXT NOT NULL,
        status TEXT DEFAULT 'PENDING_APPROVAL',
        created_at TEXT NOT NULL,
        reviewed_at TEXT,
        reviewed_by TEXT
    );
    """)

    conn.commit()
    conn.close()


def insert_feature_hypothesis(data: Dict[str, Any]) -> str:
    """Logs a new macroeconomic or quantitative feature hypothesis."""
    init_feature_lab_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    h_id = data.get("hypothesis_id", f"HYP_{data.get('symbol')}_{int(datetime.now().timestamp())}")
    now_iso = datetime.now(timezone.utc).isoformat()

    cur.execute("""
    INSERT OR REPLACE INTO feature_hypotheses (
        hypothesis_id, symbol, category, title, mathematical_formula, rationale, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        h_id,
        data.get("symbol", "PORTFOLIO"),
        data.get("category", "Macro Lead-Lag"),
        data.get("title", ""),
        data.get("mathematical_formula", ""),
        data.get("rationale", ""),
        now_iso
    ))

    conn.commit()
    conn.close()
    return h_id


def insert_feature_experiment(exp: Dict[str, Any]) -> str:
    """Records an empirical walk-forward backtest and SHAP importance audit."""
    init_feature_lab_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    e_id = exp.get("experiment_id", f"EXP_{exp.get('symbol')}_{exp.get('feature_name')}_{int(datetime.now().timestamp())}")
    now_iso = datetime.now(timezone.utc).isoformat()

    cur.execute("""
    INSERT OR REPLACE INTO feature_experiments (
        experiment_id, hypothesis_id, symbol, feature_name, target_model,
        train_window, oos_window, baseline_auc, candidate_auc, auc_lift,
        baseline_sharpe, candidate_sharpe, mean_shap_value, shap_rank,
        shap_regime_stability, directional_correlation, leakage_audit, artifact_path, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        e_id,
        exp.get("hypothesis_id", "HYP_UNKNOWN"),
        exp.get("symbol", "USDCAD"),
        exp.get("feature_name", "candidate_feature"),
        exp.get("target_model", "Model 1 (Directional LightGBM)"),
        exp.get("train_window", "3 Years Rolling"),
        exp.get("oos_window", "1 Year Purged OOS"),
        float(exp.get("baseline_auc", 0.50)),
        float(exp.get("candidate_auc", 0.50)),
        float(exp.get("auc_lift", 0.0)),
        float(exp.get("baseline_sharpe", 1.0)),
        float(exp.get("candidate_sharpe", 1.0)),
        float(exp.get("mean_shap_value", 0.0)),
        int(exp.get("shap_rank", 99)),
        exp.get("shap_regime_stability", "STABLE"),
        float(exp.get("directional_correlation", 0.0)),
        exp.get("leakage_audit", "PASSED_STRICT_CAUSAL"),
        str(exp.get("artifact_path", "")),
        now_iso
    ))

    conn.commit()
    conn.close()
    return e_id


def insert_feature_proposal(prop: Dict[str, Any]) -> str:
    """Proposes a winning feature candidate for staging into production models."""
    init_feature_lab_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    p_id = prop.get("proposal_id", f"PROP_{prop.get('symbol')}_{prop.get('feature_name')}_{int(datetime.now().timestamp())}")
    now_iso = datetime.now(timezone.utc).isoformat()

    cur.execute("""
    INSERT OR REPLACE INTO feature_production_proposals (
        proposal_id, experiment_id, symbol, target_model, feature_name,
        title, expected_auc_lift, mean_shap_attribution, formula_code,
        empirical_rationale, status, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING_APPROVAL', ?)
    """, (
        p_id,
        prop.get("experiment_id", ""),
        prop.get("symbol", "USDCAD"),
        prop.get("target_model", "Model 1 (Directional LightGBM)"),
        prop.get("feature_name", ""),
        prop.get("title", ""),
        float(prop.get("expected_auc_lift", 0.0)),
        float(prop.get("mean_shap_attribution", 0.0)),
        prop.get("formula_code", ""),
        prop.get("empirical_rationale", ""),
        now_iso
    ))

    conn.commit()
    conn.close()
    return p_id


def get_pending_feature_proposals() -> List[Dict[str, Any]]:
    """Retrieves feature candidates awaiting human review."""
    init_feature_lab_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM feature_production_proposals WHERE status = 'PENDING_APPROVAL' ORDER BY created_at DESC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def approve_feature_proposal(proposal_id: str, reviewed_by: str = "USER") -> bool:
    """
    Marks a feature proposal as APPROVED_STAGED.
    STRICT GOVERNANCE: Stages the feature for the next scheduled model retrain cycle.
    Does NOT overwrite production joblib model files without explicit approval.
    """
    init_feature_lab_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    now_iso = datetime.now(timezone.utc).isoformat()

    cur.execute("""
    UPDATE feature_production_proposals
    SET status = 'APPROVED_STAGED', reviewed_at = ?, reviewed_by = ?
    WHERE proposal_id = ?
    """, (now_iso, reviewed_by, proposal_id))

    conn.commit()
    conn.close()
    return True


def reject_feature_proposal(proposal_id: str, reviewed_by: str = "USER") -> bool:
    """Rejects a feature proposal, permanently shelving it."""
    init_feature_lab_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    now_iso = datetime.now(timezone.utc).isoformat()

    cur.execute("""
    UPDATE feature_production_proposals
    SET status = 'REJECTED', reviewed_at = ?, reviewed_by = ?
    WHERE proposal_id = ?
    """, (now_iso, reviewed_by, proposal_id))

    conn.commit()
    conn.close()
    return True


def get_feature_experiments(symbol: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves historical feature research experiments."""
    init_feature_lab_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    if symbol and symbol != "ALL":
        cur.execute("SELECT * FROM feature_experiments WHERE symbol = ? ORDER BY auc_lift DESC, mean_shap_value DESC", (symbol.upper(),))
    else:
        cur.execute("SELECT * FROM feature_experiments ORDER BY auc_lift DESC, mean_shap_value DESC")

    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_feature_lab_summary() -> Dict[str, Any]:
    """Computes summary statistics across all feature research experiments."""
    init_feature_lab_tables()
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*), AVG(auc_lift), MAX(auc_lift) FROM feature_experiments")
    row = cur.fetchone()
    total_experiments = row[0] or 0
    avg_auc_lift = row[1] or 0.0
    max_auc_lift = row[2] or 0.0

    cur.execute("SELECT COUNT(*) FROM feature_production_proposals WHERE status = 'PENDING_APPROVAL'")
    pending_count = cur.fetchone()[0] or 0

    cur.execute("SELECT COUNT(*) FROM feature_production_proposals WHERE status = 'APPROVED_STAGED'")
    staged_count = cur.fetchone()[0] or 0

    conn.close()
    return {
        "total_experiments": total_experiments,
        "avg_auc_lift": round(avg_auc_lift, 4),
        "max_auc_lift": round(max_auc_lift, 4),
        "pending_proposals": pending_count,
        "staged_features": staged_count
    }


if __name__ == "__main__":
    init_feature_lab_tables()
    print("✅ Feature Lab database initialized successfully.")
    print("Summary:", get_feature_lab_summary())
