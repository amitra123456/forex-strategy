with open('15m_system/eval_swing_model.py', 'r') as f:
    content = f.read()

patch = """
            # I must ensure session features exist in df_clean
            # df_clean already has them if I didn't drop them!
            # Wait, I did not inject the structural features in the beginning!
            # Let's just run it as is, I will patch it to calculate session features.
"""

# I need to add structural features to the pipeline in eval_swing_model
import_patch = """from features.gbpusd.swing_features import add_swing_capture_features
from features.common.price_volatility import calculate_atr
from features.common.targets import calculate_alpha_targets, calculate_triple_barrier_gate_targets
from features.common.time_session import add_time_and_session_features
from features.common.structural import add_structural_features, add_asian_range_features"""

content = content.replace("""from features.gbpusd.swing_features import add_swing_capture_features
from features.common.price_volatility import calculate_atr
from features.common.targets import calculate_alpha_targets, calculate_triple_barrier_gate_targets""", import_patch)

call_patch = """    print("2. Injecting Advanced Swing Features...")
    df = add_time_and_session_features(df)
    df = add_structural_features(df)
    df = add_asian_range_features(df, session_col='session')
    df = add_swing_capture_features(df)"""

content = content.replace("""    print("2. Injecting Advanced Swing Features...")
    df = add_swing_capture_features(df)""", call_patch)

block_patch = """            ny_chop = (df_clean['session'] == 'NY_Overlap') & (df_clean['london_break_state'] == 0)
            asia_chop = (df_clean['session'] == 'Asia') & (df_clean['london_break_state'] == 0)
            comp = (df_clean['asian_range_z'] < 0) & (df_clean['london_break_state'] == 0)
            vl = (df_clean['m1_prob_up'] >= m1) & (df_clean['gate_success_prob'] >= m3) & (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp
            vs = (df_clean['m1_prob_dn'] >= m1) & (df_clean['gate_success_prob'] >= m3) & (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp"""

content = content.replace("""            vl = (df_clean['m1_prob_up'] >= m1) & (df_clean['gate_success_prob'] >= m3) & (cost_ratio <= cost_limit)
            vs = (df_clean['m1_prob_dn'] >= m1) & (df_clean['gate_success_prob'] >= m3) & (cost_ratio <= cost_limit)""", block_patch)

with open('15m_system/eval_swing_model.py', 'w') as f:
    f.write(content)
