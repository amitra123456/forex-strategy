import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import pyarrow.parquet as pq

def main():
    table = pq.read_table('data/processed/eurjpy_mtf_features_12y.parquet', filters=[('time', '>=', pd.Timestamp('2026-11-01', tz='UTC'))])
    df = table.to_pandas()
    df['time'] = pd.to_datetime(df['time'], utc=True)
    df = df.sort_values('time').reset_index(drop=True)

    from research.eurjpy_microstructure_vwap_tpo_lab import add_vwap_features, add_delta_profile_features, add_tpo_market_profile_features
    df = add_vwap_features(df)
    df = add_delta_profile_features(df)
    df = add_tpo_market_profile_features(df)

    from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
    from scripts.backtest_eurjpy_improvements import calculate_metrics

    p_m1_all = compute_ml_probabilities(df, 'EURJPY', 'M15')
    p_m3_bull_all = compute_model3_probabilities(df, 'EURJPY', direction=1, timeframe='M15')
    p_m3_bear_all = compute_model3_probabilities(df, 'EURJPY', direction=-1, timeframe='M15')
    p_h1_all = np.where(df['close'].values >= df['ema_50'].values, 0.55, 0.45)

    crash_mask = (df['time'] >= '2026-11-09') & (df['time'] <= '2026-11-16')
    df_crash = df[crash_mask].reset_index(drop=True)
    p_m1 = p_m1_all[crash_mask]
    p_m3_bull = p_m3_bull_all[crash_mask]
    p_m3_bear = p_m3_bear_all[crash_mask]
    p_h1 = p_h1_all[crash_mask]

    times = df_crash['time'].values
    highs = df_crash['high'].values
    lows = df_crash['low'].values
    closes = df_crash['close'].values
    pip_mult = 100.0

    tp = 12
    sl = 24

    trades = []
    in_pos = False
    pos_side, pos_entry, pos_sl, pos_tp = None, 0.0, 0.0, 0.0
    pos_idx = 0

    for i in range(1, len(df_crash)):
        t = pd.Timestamp(times[i])
        h, l, c = highs[i], lows[i], closes[i]
        if in_pos:
            bars_held = i - pos_idx
            is_friday = (t.weekday() == 4 and (t.hour > 20 or (t.hour == 20 and t.minute >= 45)))
            hit_tp, hit_sl = False, False
            if pos_side == 'BUY':
                if l <= pos_sl and h >= pos_tp: hit_sl = True
                elif h >= pos_tp: hit_tp = True
                elif l <= pos_sl: hit_sl = True
            else:
                if h >= pos_sl and l <= pos_tp: hit_sl = True
                elif l <= pos_tp: hit_tp = True
                elif h >= pos_sl: hit_sl = True
                
            if hit_tp or hit_sl or is_friday or bars_held >= 24:
                if hit_tp: pips = tp
                elif hit_sl: pips = -sl
                else: pips = (c - pos_entry)*pip_mult if pos_side == 'BUY' else (pos_entry - c)*pip_mult
                trades.append({'time': t, 'side': pos_side, 'pips': pips, 'status': 'WIN' if pips > 0 else 'LOSS'})
                in_pos = False
                
        if not in_pos:
            if t.hour in [21, 22, 23] or t.weekday() >= 5: continue
            p1 = p_m1[i-1]
            p3b = p_m3_bull[i-1]
            p3s = p_m3_bear[i-1]
            h1 = p_h1[i-1]
            
            long_edge = (p1 >= 0.55) and (p3b >= 0.42) and (h1 >= 0.50)
            short_edge = (p1 <= 0.46) and (p3s >= 0.42) and (h1 <= 0.50)
            
            # Microstructure filters
            vwap_val = df_crash['daily_vwap'].values[i-1]
            long_edge = long_edge and (closes[i-1] >= vwap_val)
            short_edge = short_edge and (closes[i-1] <= vwap_val)
            
            d_norm = df_crash['norm_delta_16b'].values[i-1]
            b_abs = df_crash['bullish_absorption'].values[i-1]
            s_abs = df_crash['bearish_absorption'].values[i-1]
            long_edge = long_edge and ((d_norm >= 0.0) or (b_abs == 1.0))
            short_edge = short_edge and ((d_norm <= 0.0) or (s_abs == 1.0))
            
            val_dist = df_crash['dist_prior_val_atr'].values[i-1]
            vah_dist = df_crash['dist_prior_vah_atr'].values[i-1]
            val_rec = df_crash['val_reclaim_bull'].values[i-1]
            vah_rej = df_crash['vah_rejection_bear'].values[i-1]
            if val_dist < -0.8 and val_rec == 0: long_edge = False
            if vah_dist > 0.8 and vah_rej == 0: short_edge = False
            
            entry_p = closes[i-1]
            if long_edge:
                in_pos = True
                pos_side = 'BUY'
                pos_entry = entry_p
                pos_sl = entry_p - sl / pip_mult
                pos_tp = entry_p + tp / pip_mult
                pos_idx = i
            elif short_edge:
                in_pos = True
                pos_side = 'SELL'
                pos_entry = entry_p
                pos_sl = entry_p + sl / pip_mult
                pos_tp = entry_p - tp / pip_mult
                pos_idx = i

    df_res = pd.DataFrame(trades)
    print(f'Crash Week Trades: {len(df_res)}')
    if len(df_res) > 0:
        for _, r in df_res.iterrows():
            print(f"{r['time']} | {r['side']} | {r['pips']:+5.1f}p | {r['status']}")
        m = calculate_metrics(df_res)
        print(f"Summary: WR={m['win_rate']:.1f}% | Net={m['net_pips']:+.1f}p | PF={m['profit_factor']:.2f}")

if __name__ == '__main__':
    main()
