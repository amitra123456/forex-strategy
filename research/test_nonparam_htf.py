import pandas as pd
import numpy as np
import lightgbm as lgb

df = pd.read_parquet('data/processed/usdcad_5tier_normalized_12y.parquet')
df['time'] = pd.to_datetime(df['time'], utc=True)
df.sort_values('time', inplace=True)
df.reset_index(drop=True, inplace=True)

train_mask = df['year'] <= 2021
test_mask = df['year'] >= 2022

feats_m15_4 = ['norm_ret_1b', 'norm_ret_3b', 'norm_dist_ema20', 'rsi_norm']
clf = lgb.LGBMClassifier(n_estimators=150, max_depth=4, learning_rate=0.03, num_leaves=15, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1)
clf.fit(df.loc[train_mask, feats_m15_4].values, df.loc[train_mask, 'target_dir_4b'].values)
df['p_m15'] = clf.predict_proba(df[feats_m15_4].values)[:, 1]

# Non-parametric HTF states using EMA 20/50 spread
df['d1_st'] = np.where(df['d1_norm_ema_spread_20_50'] > 0, 'BULL', 'BEAR')
df['h4_st'] = np.where(df['h4_norm_ema_spread_20_50'] > 0, 'BULL', 'BEAR')
df['h1_st'] = np.where(df['h1_norm_ema_spread_20_50'] > 0, 'BULL', 'BEAR')
df['state_3t'] = df['d1_st'] + '_' + df['h4_st'] + '_' + df['h1_st']
df['prev_state_3t'] = df['state_3t'].shift(1)

def run_bt(m1_gate):
    N = len(df)
    times = df['time'].values
    opens = df['open'].values
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    atrs = df['atr_15'].values
    hours = df['time'].dt.hour.values
    dows = df['time'].dt.dayofweek.values
    st_3t = df['state_3t'].values
    p_st_3t = df['prev_state_3t'].values
    preds = df['p_m15'].values

    trades = []
    last_exit = -1
    for i in range(100, N - 1):
        if i <= last_exit: continue
        hr = hours[i]
        dow = dows[i]
        if not (6 <= hr <= 15): continue
        if dow == 6: continue
        if dow == 4 and hr >= 15: continue

        c_st = st_3t[i]
        p_st = p_st_3t[i]
        sig = None
        if p_st == 'BULL_BULL_BEAR' and c_st == 'BULL_BULL_BULL': sig = 'BUY'
        elif p_st == 'BEAR_BEAR_BULL' and c_st == 'BEAR_BEAR_BEAR': sig = 'SELL'
        elif p_st == 'BEAR_BEAR_BEAR' and c_st == 'BEAR_BEAR_BULL': sig = 'SELL'
        if sig is None: continue

        p_m = preds[i]
        if sig == 'BUY' and p_m < m1_gate: continue
        if sig == 'SELL' and p_m > (1.0 - m1_gate): continue

        entry_p = opens[i + 1]
        cur_atr = atrs[i] if atrs[i] > 0.0005 else 0.0010
        sl_dist = 1.5 * cur_atr
        tp_dist = 2.5 * cur_atr
        sl_p = entry_p - sl_dist if sig == 'BUY' else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == 'BUY' else entry_p - tp_dist

        exit_p = None
        exit_idx = None
        for k in range(i + 1, min(i + 1 + 16, N)):
            if dows[k] == 4 and hours[k] >= 19: exit_p = closes[k]; exit_idx = k; break
            if sig == 'BUY':
                if lows[k] <= sl_p: exit_p = sl_p; exit_idx = k; break
                elif highs[k] >= tp_p: exit_p = tp_p; exit_idx = k; break
            else:
                if highs[k] >= sl_p: exit_p = sl_p; exit_idx = k; break
                elif lows[k] <= tp_p: exit_p = tp_p; exit_idx = k; break
        if exit_p is None:
            exit_idx = min(i + 16, N - 1)
            exit_p = closes[exit_idx]

        pnl_pips = (exit_p - entry_p) * 10000.0 if sig == 'BUY' else (entry_p - exit_p) * 10000.0
        pnl_r = pnl_pips / (sl_dist * 10000.0)
        is_oos = (pd.to_datetime(times[i+1], utc=True) >= pd.to_datetime('2022-01-01', utc=True))
        trades.append({'pnl_r': pnl_r, 'is_oos': is_oos})
        last_exit = exit_idx

    tdf = pd.DataFrame(trades)
    oos = tdf[tdf['is_oos']]
    w12 = tdf[tdf['pnl_r']>0]['pnl_r'].sum()
    l12 = abs(tdf[tdf['pnl_r']<=0]['pnl_r'].sum())
    wo = oos[oos['pnl_r']>0]['pnl_r'].sum()
    lo = abs(oos[oos['pnl_r']<=0]['pnl_r'].sum())
    pf12 = w12/l12 if l12>0 else 99
    pfo = wo/lo if lo>0 else 99
    net12 = tdf['pnl_r'].sum()
    net_o = oos['pnl_r'].sum()
    wr12 = (tdf['pnl_r']>0).mean()*100
    wro = (oos['pnl_r']>0).mean()*100
    print(f'Gate: {m1_gate:.2f} | 12Y: {len(tdf):4d} trds, Net: {net12:+6.1f}R, PF: {pf12:.2f}, WR: {wr12:4.1f}% | OOS: {len(oos):3d} trds, Net: {net_o:+5.1f}R, PF: {pfo:.2f}, WR: {wro:4.1f}%')

for g in [0.0, 0.50, 0.51, 0.52]:
    run_bt(g)
