with open('build_xauusd.py', 'r') as f:
    content = f.read()

import_patch = """from features.common.structural import add_structural_features, add_asian_range_features
from features.pairs.xauusd_features import add_xauusd_alpha_features, add_xauusd_gate_regimes
from data.ingestion import merge_daily_to_15m"""

content = content.replace("from features.common.structural import add_structural_features, add_asian_range_features\nfrom features.pairs.xauusd_features import add_xauusd_alpha_features", import_patch)

merge_patch = """    df = add_xauusd_alpha_features(df)
    
    print("2.8. Loading and Merging Macro Gate Data (Strict 1-Day Lag)...")
    try:
        df_daily = pd.read_csv("15m_system/data/raw/xauusd_macro_daily.csv", index_col='Date', parse_dates=True)
        df_daily.index = pd.DatetimeIndex(df_daily.index).tz_localize('UTC')
        df_daily = add_xauusd_gate_regimes(df_daily)
        df = merge_daily_to_15m(df, df_daily)
    except Exception as e:
        print(f"Warning: Macro data merge failed: {e}")"""

content = content.replace("    df = add_xauusd_alpha_features(df)", merge_patch)

# Update m3_feats list
m3_patch = """    m3_feats = m1_feats.copy()
    macro_cols = ['real_yield_chg20', 'real_yield_z252', 'dxy_ret20', 'gvz_z60', 'gld_ret5']
    for col in macro_cols:
        if col in df.columns:
            m3_feats.append(col)"""

content = content.replace("    m3_feats = m1_feats.copy()", m3_patch)

with open('build_xauusd.py', 'w') as f:
    f.write(content)
