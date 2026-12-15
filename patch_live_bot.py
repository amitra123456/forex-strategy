with open('trading/execution_loop.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix models
content = content.replace('20260930_1249', '20260930_1519')

# Add missing features logic
import_patch = """from features.common.structural import add_structural_features, add_asian_range_features
from features.gbpusd.alpha import add_gbpusd_alpha_features

def add_new_features(df):
    df['ema_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['ema_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['dist_ema_50'] = (df['Close'] - df['ema_50']) / df['atr_15']
    df['dist_ema_200'] = (df['Close'] - df['ema_200']) / df['atr_15']
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['rsi_14'] = 100 - (100 / (1 + gain / loss))
    df['atr_4h'] = df['High'].rolling(16).max() - df['Low'].rolling(16).min()
    df['volatility_ratio'] = df['atr_15'] / df['atr_4h']
    return df
"""
content = content.replace('from features.gbpusd.alpha import add_gbpusd_alpha_features', import_patch)

call_patch = """    df = add_gbpusd_alpha_features(df)
    df = add_new_features(df)"""
content = content.replace('    df = add_gbpusd_alpha_features(df)', call_patch)

# Fix TP/SL
tp_patch = """                    is_inside = df_live['london_break_state'].iloc[-1] == 0
                    tp_mult = 2.5
                    sl_mult = 1.2"""
content = content.replace("""                    is_inside = df_live['london_break_state'].iloc[-1] == 0
                    tp_mult = float(db_params.get('tp_atr_mult_inside', 0.8)) if is_inside else float(db_params.get('tp_atr_mult', 1.2))
                    sl_mult = float(db_params.get('sl_atr_mult', 1.0))""", tp_patch)

# Fix FVG
fvg_patch = """                        # Asian Chop Block
                        if is_inside and df_live['session'].iloc[-1] == 'Asia':
                            continue
                            
                        # Overextension Block
                        if m1_signal == 1 and (df_live['dist_ema_200'].iloc[-1] > 3.0 or df_live['rsi_14'].iloc[-1] > 70):
                            continue
                        if m1_signal == -1 and (df_live['dist_ema_200'].iloc[-1] < -3.0 or df_live['rsi_14'].iloc[-1] < 30):
                            continue"""
content = content.replace("""                        # Check strict FVG confirmation for Mean Reversion
                        if is_inside and db_params.get('enable_fvg_filter'):
                            if m1_signal == 1 and df_live['fvg_up'].iloc[-1] != 1:
                                continue # Blocked
                            if m1_signal == -1 and df_live['fvg_dn'].iloc[-1] != 1:
                                continue # Blocked""", fvg_patch)

with open('trading/execution_loop.py', 'w', encoding='utf-8') as f:
    f.write(content)
