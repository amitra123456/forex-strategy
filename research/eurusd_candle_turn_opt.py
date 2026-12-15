import pandas as pd
import numpy as np

df = pd.read_parquet('data/EURUSD_M1.parquet')

# Core indicators
df['ma'] = df['close'].rolling(20).mean()
df['std'] = df['close'].rolling(20).std()
df['upper'] = df['ma'] + (2.0 * df['std'])
df['lower'] = df['ma'] - (2.0 * df['std'])
df['bb_width'] = (df['upper'] - df['lower']) * 10000
df['dist_to_ma'] = (df['close'] - df['ma']) * 10000

high_low = df['high'] - df['low']
high_close = np.abs(df['high'] - df['close'].shift())
low_close = np.abs(df['low'] - df['close'].shift())
tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
df['atr'] = tr.ewm(alpha=1/14, adjust=False).mean() * 10000
df['body_size'] = np.abs(df['close'] - df['open']) * 10000
df['hour'] = df['time'].dt.hour

# Asian Session
df['session_valid'] = ((df['hour'] >= 22) | (df['hour'] <= 4)).astype(int)
df['session_valid'] = np.where(df['hour'] == 21, 0, df['session_valid'])

# Signal Generation
df['signal'] = 0
df.loc[(df['low'] < df['lower']) & (df['close'] > df['lower']) & (df['session_valid'] == 1), 'signal'] = 1
df.loc[(df['high'] > df['upper']) & (df['close'] < df['upper']) & (df['session_valid'] == 1), 'signal'] = -1

# Extract raw signals
base_trades = []
arr_open = df['open'].values
arr_high = df['high'].values
arr_low = df['low'].values
arr_close = df['close'].values
arr_sig = df['signal'].values
hold_bars = 120

for i in range(20, len(df) - hold_bars):
    if arr_sig[i] != 0:
        if df['body_size'].iloc[i] < 0.3: continue
        if df['bb_width'].iloc[i] > 3.8 and df['atr'].iloc[i] < 0.75: continue
        base_trades.append({
            'idx': i,
            'pos_type': arr_sig[i]
        })

def simulate_trades(trades_list, wait_for_turn=False, max_wait_bars=5):
    sl_pips = 9.0
    tp_pips = 3.0
    spread_pips = 0.4
    
    resolved = []
    trade_end_idx = 0
    
    for t in trades_list:
        i = t['idx']
        if i <= trade_end_idx: continue
        
        pos_type = t['pos_type']
        entry_idx = i + 1
        
        # CONFIRMATION LOGIC
        if wait_for_turn:
            turn_found = False
            for w in range(1, max_wait_bars + 1):
                if i + w >= len(df) - hold_bars: break
                
                c_open = arr_open[i+w]
                c_close = arr_close[i+w]
                
                if pos_type == 1 and c_close > c_open: # Turned Green
                    entry_idx = i + w + 1
                    turn_found = True
                    break
                elif pos_type == -1 and c_close < c_open: # Turned Red
                    entry_idx = i + w + 1
                    turn_found = True
                    break
                    
            if not turn_found:
                # If it didn't turn within max_wait_bars, we skip the trade entirely
                continue
                
        # Skip if we advanced past the end index due to overlapping
        if entry_idx <= trade_end_idx: continue

        entry_price = arr_open[entry_idx]
        
        if pos_type == 1:
            entry_price += (spread_pips / 10000.0)
            sl = entry_price - (sl_pips / 10000.0)
            tp = entry_price + (tp_pips / 10000.0)
        else:
            entry_price -= (spread_pips / 10000.0)
            sl = entry_price + (sl_pips / 10000.0)
            tp = entry_price - (tp_pips / 10000.0)
            
        pnl = 0
        end_j = entry_idx + hold_bars
        for j in range(entry_idx, min(entry_idx+hold_bars, len(df))): 
            curr_h = arr_high[j]
            curr_l = arr_low[j]
            if pos_type == 1:
                if curr_l <= sl: pnl = -sl_pips; end_j = j; break
                elif curr_h >= tp: pnl = tp_pips; end_j = j; break
            else:
                if curr_h >= sl: pnl = -sl_pips; end_j = j; break
                elif curr_l <= tp: pnl = tp_pips; end_j = j; break
                
        if pnl == 0:
            close_price = arr_open[entry_idx+hold_bars]
            pnl = (close_price - entry_price) * 10000.0 if pos_type == 1 else (entry_price - close_price) * 10000.0
            
        resolved.append(pnl)
        trade_end_idx = end_j
        
    return resolved

# RUN SIMULATIONS
print("=== RESEARCH: 'TURN OF THE CANDLE' ON EURUSD ===")

# 1. Baseline (Immediate Entry)
res_base = simulate_trades(base_trades, wait_for_turn=False)
pnl_base = pd.Series(res_base)
wr_base = (pnl_base > 0).mean()

print("\n1. BASELINE (Immediate Entry - Current Logic)")
print(f"Trades Taken: {len(res_base)}")
print(f"Win Rate: {wr_base:.1%}")
print(f"Net PnL: {pnl_base.sum():.1f} pips")

# 2. Momentum Confirmation (Wait for Color Flip)
res_conf = simulate_trades(base_trades, wait_for_turn=True, max_wait_bars=3)
pnl_conf = pd.Series(res_conf)
wr_conf = (pnl_conf > 0).mean()

print("\n2. 'TURN OF THE CANDLE' (Wait for M1 Color Flip)")
print(f"Trades Taken: {len(res_conf)}")
print(f"Win Rate: {wr_conf:.1%}")
print(f"Net PnL: {pnl_conf.sum():.1f} pips")
