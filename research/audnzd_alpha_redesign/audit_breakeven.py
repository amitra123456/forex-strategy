import sys
from pathlib import Path
import sqlite3
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import load_candles
from analysis.simulation_engine import run_forex_simulation

conn = sqlite3.connect(PROJECT_ROOT / "data" / "forex_params.db")
p = pd.read_sql("SELECT * FROM pair_parameters WHERE symbol='AUDNZD'", conn).to_dict(orient="records")[0]

df = load_candles(symbol="AUDNZD", timeframe_str="M15", date_range="Last 1 Year")

print("=== EMPIRICAL AUDNZD BREAKEVEN SENSITIVITY AUDIT (1 YEAR) ===")
trades_df_off, _, m_off = run_forex_simulation(
    df=df, symbol="AUDNZD",
    target_mode=p["target_mode"], sl_atr_mult=p["sl_atr_mult"], tp_atr_mult=p["tp_atr_mult"],
    max_hold_bars=p["max_hold_bars"], filter_chop=False, filter_smc=False,
    session_allowed=[(0, 24)], spread_pips=p["spread_pips"], lot_size=p["lot_size"],
    engine_mode=p["engine_mode"], enable_breakeven=False, enable_trailing=False,
    use_meta_model=False, use_model3_gate=bool(p["use_model3"]), model3_threshold=p["model3_threshold"],
    long_thresh=p["long_thresh"], short_thresh=p["short_thresh"], timeframe=p["timeframe"],
    block_rollover=True, long_slope_mode="Off", short_slope_mode="Off"
)
pf_base = m_off.get("profit_factor", 0)
print(f"Breakeven OFF: Trades={m_off.get('trades')}, WR={m_off.get('win_rate_pct')}%, PF={pf_base:.2f}, Pips={m_off.get('total_pips'):+,.1f}p, GrossWin=${m_off.get('win_count', 0)*m_off.get('avg_win_dollar', 0):.2f}, GrossLoss=${m_off.get('loss_count', 0)*m_off.get('avg_loss_dollar', 0):.2f}")

for be_dist in [4.0, 6.0, 8.0, 10.0, 12.0, 15.0]:
    trades_df_on, _, m_on = run_forex_simulation(
        df=df, symbol="AUDNZD",
        target_mode=p["target_mode"], sl_atr_mult=p["sl_atr_mult"], tp_atr_mult=p["tp_atr_mult"],
        max_hold_bars=p["max_hold_bars"], filter_chop=False, filter_smc=False,
        session_allowed=[(0, 24)], spread_pips=p["spread_pips"], lot_size=p["lot_size"],
        engine_mode=p["engine_mode"], enable_breakeven=True, breakeven_trigger_pips=be_dist,
        enable_trailing=False, use_meta_model=False, use_model3_gate=bool(p["use_model3"]),
        model3_threshold=p["model3_threshold"], long_thresh=p["long_thresh"], short_thresh=p["short_thresh"],
        timeframe=p["timeframe"], block_rollover=True, long_slope_mode="Off", short_slope_mode="Off"
    )
    pf = m_on.get("profit_factor", 0)
    pf_drop = ((pf - pf_base) / pf_base) * 100
    pips = m_on.get("total_pips", 0)
    pips_drop = ((pips - m_off.get("total_pips")) / m_off.get("total_pips")) * 100
    print(f"BE Trigger {be_dist:4.1f}p: Trades={m_on.get('trades'):4d} | WR={m_on.get('win_rate_pct'):5.1f}% | PF={pf:4.2f} ({pf_drop:+5.1f}%) | Pips={pips:+7.1f}p ({pips_drop:+5.1f}%)")
