with open('build_xauusd.py', 'r') as f:
    content = f.read()

import_patch = """from features.common.structural import add_structural_features, add_asian_range_features
from features.pairs.xauusd_features import add_xauusd_alpha_features"""

content = content.replace("from features.common.structural import add_structural_features, add_asian_range_features", import_patch)

call_patch = """    df = add_swing_capture_features(df)
    print("2.5. Injecting Institutional XAUUSD Physics (LBMA, Overnight, Drawdown)...")
    df = add_xauusd_alpha_features(df)"""

content = content.replace("    df = add_swing_capture_features(df)", call_patch)

feats_patch = """    m1_feats = [
        'dist_ema_20', 'dist_ema_50', 'dist_ema_200', 'rsi_14', 'volatility_ratio',
        'london_break_state', 'session_idx', 'fvg_up', 'fvg_dn', 'asian_range_z',
        'overnight_ret', 'session_ret_asia', 'session_ret_london',
        'mins_to_lbma_am', 'mins_to_lbma_pm', 'dd_from_ath'
    ]
    
    sm1_feats = [
        'sweep_high_reject', 'sweep_low_reject', 'upper_wick_ratio', 'lower_wick_ratio',
        'mtf_momentum_1h', 'mtf_momentum_4h', 'cvd_ratio', 'dist_daily_vwap', 
        'bb_width', 'bb_width_z', 'is_compressed',
        'overnight_ret', 'session_ret_asia', 'session_ret_london',
        'mins_to_lbma_am', 'mins_to_lbma_pm', 'dd_from_ath'
    ]"""

old_feats = """    m1_feats = [
        'dist_ema_20', 'dist_ema_50', 'dist_ema_200', 'rsi_14', 'volatility_ratio',
        'london_break_state', 'session_idx', 'fvg_up', 'fvg_dn', 'asian_range_z'
    ]
    
    sm1_feats = [
        'sweep_high_reject', 'sweep_low_reject', 'upper_wick_ratio', 'lower_wick_ratio',
        'mtf_momentum_1h', 'mtf_momentum_4h', 'cvd_ratio', 'dist_daily_vwap', 
        'bb_width', 'bb_width_z', 'is_compressed'
    ]"""

content = content.replace(old_feats, feats_patch)

with open('build_xauusd.py', 'w') as f:
    f.write(content)
