import sqlite3
import datetime

def update_db():
    conn = sqlite3.connect('data/forex_params.db')
    cur = conn.cursor()
    
    # Check if columns exist, if not add them
    cur.execute("PRAGMA table_info(pair_parameters)")
    columns = [col[1] for col in cur.fetchall()]
    
    new_cols = {
        'cost_ratio_limit': 'REAL',
        'tp_atr_mult_inside': 'REAL',
        'enable_session_filter': 'INTEGER',
        'enable_asian_z_filter': 'INTEGER',
        'enable_fvg_filter': 'INTEGER',
    }
    
    for col, ctype in new_cols.items():
        if col not in columns:
            cur.execute(f"ALTER TABLE pair_parameters ADD COLUMN {col} {ctype} DEFAULT 0")
            
    # Update GBPUSD
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    
    update_sql = """
    UPDATE pair_parameters
    SET 
        max_hold_bars = 16,
        sl_atr_mult = 1.0,
        tp_atr_mult = 1.2,
        tp_atr_mult_inside = 0.8,
        enable_breakeven = 0,
        enable_trailing = 0,
        long_thresh = 0.35,
        short_thresh = 0.35,
        cost_ratio_limit = 0.20,
        enable_session_filter = 1,
        enable_asian_z_filter = 1,
        enable_fvg_filter = 1,
        updated_at = ?
    WHERE symbol = 'GBPUSD'
    """
    
    cur.execute(update_sql, (now,))
    conn.commit()
    print("Database updated for GBPUSD with the latest optimized parameters!")
    conn.close()

if __name__ == "__main__":
    update_db()
