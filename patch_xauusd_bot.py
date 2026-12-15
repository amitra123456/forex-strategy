import os
with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

import_patch = '''import MetaTrader5 as mt5
import json'''
content = content.replace('import MetaTrader5 as mt5', import_patch)

old_hyper = '''    # HYPERPARAMETERS
    # Core Momentum (2% Risk, Surgical Setup)
    M1_ALPHA_THR = 0.38
    M1_GATE_THR = 0.45    # 63%+ WR surgical macro gate
    
    # Swing Alpha (1% Risk, High Volume Capture setup)
    SM1_ALPHA_THR = 0.33
    SM1_GATE_THR = 0.15   # Captures 50%+ of raw market swings
    VWAP_DISCOUNT = 0.3   # Loosened from 0.5 to allow shallower dip captures'''

new_hyper = '''    # DYNAMIC CONFIGURATION
    config_path = os.path.join(PROJECT_ROOT, 'trading', 'dual_config.json')'''
content = content.replace(old_hyper, new_hyper)

old_logic = '''            # --- 1. PREDICT CORE MOMENTUM (M1) ---'''
new_logic = '''            try:
                with open(config_path, 'r') as f:
                    cfg = json.load(f)['XAUUSD']
                M1_ALPHA_THR = cfg['M1_ALPHA_THR']
                M1_GATE_THR = cfg['M1_GATE_THR']
                SM1_ALPHA_THR = cfg['SM1_ALPHA_THR']
                SM1_GATE_THR = cfg['SM1_GATE_THR']
                VWAP_DISCOUNT = cfg['VWAP_DISCOUNT']
                RISK_M1 = cfg['RISK_M1']
                RISK_SM1 = cfg['RISK_SM1']
                if not cfg['IS_ACTIVE']:
                    time.sleep(10)
                    continue
            except Exception as e:
                print(f"Config read error: {e}")
                time.sleep(5)
                continue
                
            # --- 1. PREDICT CORE MOMENTUM (M1) ---'''
content = content.replace(old_logic, new_logic)

content = content.replace('risk_pct = 2.0', 'risk_pct = RISK_M1')
content = content.replace('risk_pct = 1.0', 'risk_pct = RISK_SM1')

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
