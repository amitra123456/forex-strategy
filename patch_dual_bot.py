with open('trading/execution_loop.py', 'r', encoding='utf-8') as f:
    content = f.read()

# We need to import swing features
import_patch = """from features.gbpusd.swing_features import add_swing_capture_features
import joblib"""

if "add_swing_capture_features" not in content:
    content = content.replace("import joblib", import_patch)

# In get_live_features, add the swing features
feat_patch = """    df = add_new_features(df)
    df = add_swing_capture_features(df)"""
content = content.replace("    df = add_new_features(df)", feat_patch)

# In run_live_bot, load all 3 models
model_patch = """    # Load Models (Dual Architecture)
    m1_path = "models/live/GBPUSD_M1_20260930_1519_90d.pkl"
    sm1_path = "models/live/GBPUSD_SM1_20260930_1638.pkl"
    m3_path = "models/live/GBPUSD_M3_20260930_1249_90d.pkl"
    
    feat_path = "models/live/GBPUSD_features_20260930_1249.pkl"
    sm1_feat_path = "models/live/GBPUSD_SM1_features_20260930_1638.pkl"
    
    m1_model = joblib.load(m1_path)
    sm1_model = joblib.load(sm1_path)
    m3_model = joblib.load(m3_path)
    
    config = joblib.load(feat_path)
    sm1_config = joblib.load(sm1_feat_path)
    
    alpha_cols = config['alpha_features']
    sm1_cols = sm1_config['sm1_features']
    gate_cols = config['gate_features']"""

# We'll just replace the whole model loading block
content_split = content.split("    # Load Models")
content_split2 = content_split[1].split("if not initialize_mt5():")
content = content_split[0] + model_patch + "\n    \n    if not initialize_mt5():" + content_split2[1]

# Now the execution logic
# Let's replace everything inside the `while True: try:` block starting from `tick = mt5.symbol_info_tick(symbol)`
logic_patch = """            tick = mt5.symbol_info_tick(symbol)
            if not tick:
                time.sleep(10)
                continue
                
            df_live = get_live_features(symbol)
            if df_live is None:
                time.sleep(10)
                continue
            
            # --- 1. PREDICT CORE MOMENTUM (M1) ---
            X_alpha = df_live[alpha_cols]
            m1_probs = m1_model.predict(X_alpha)[0]
            m1_up = m1_probs[2]
            m1_dn = m1_probs[0]
            
            # --- 2. PREDICT SWING ALPHA (SM1) ---
            X_sm1 = df_live[sm1_cols]
            sm1_probs = sm1_model.predict(X_sm1)[0]
            sm1_up = sm1_probs[2]
            sm1_dn = sm1_probs[0]
            
            # --- 3. PREDICT CORE GATE (M3) ---
            X_gate = df_live[gate_cols]
            m3_probs = m3_model.predict(X_gate)[0]
            m3_success = m3_probs[2]
            
            # Extract live values
            spread_abs = tick.ask - tick.bid
            atr = df_live['atr_15'].iloc[-1]
            is_inside = df_live['london_break_state'].iloc[-1] == 0
            session = df_live['session'].iloc[-1]
            fvg_up = df_live['fvg_up'].iloc[-1]
            fvg_dn = df_live['fvg_dn'].iloc[-1]
            asian_z = df_live['asian_range_z'].iloc[-1]
            ema_200 = df_live['dist_ema_200'].iloc[-1]
            rsi_14 = df_live['rsi_14'].iloc[-1]
            vwap = df_live['dist_daily_vwap'].iloc[-1]
            
            tp_mult = 2.5
            sl_mult = 1.2
            cost_limit = 0.20
            cost_ratio = (spread_abs * 2) / (atr * tp_mult)
            
            if cost_ratio > cost_limit:
                time.sleep(60)
                continue
                
            # --- STRUCTURAL BLOCKS ---
            is_ny_chop = (session == 'NY_Overlap') and is_inside
            is_asia_chop = (session == 'Asia') and is_inside
            is_asian_comp = (asian_z < 0) and is_inside
            
            blocked_long = is_ny_chop or is_asia_chop or is_asian_comp or (is_inside and fvg_up != 1) or (ema_200 > 3.0) or (rsi_14 > 70)
            blocked_short = is_ny_chop or is_asia_chop or is_asian_comp or (is_inside and fvg_dn != 1) or (ema_200 < -3.0) or (rsi_14 < 30)
            
            # --- DEEP DISCOUNT FILTER (For SM1 Only) ---
            discount_long = (vwap < -0.5) and (rsi_14 < 48)
            discount_short = (vwap > 0.5) and (rsi_14 > 52)
            
            # --- EVALUATE SIGNALS ---
            trade_direction = None
            risk_percent = 0.0
            
            # Prioritize Core Momentum (2% Risk)
            if (m1_up >= 0.38) and (m3_success >= 0.35) and not blocked_long:
                trade_direction = "BUY"
                risk_percent = 2.0
                print(">>> CORE MOMENTUM LONG TRIGGERED (2% RISK)")
            elif (m1_dn >= 0.38) and (m3_success >= 0.35) and not blocked_short:
                trade_direction = "SELL"
                risk_percent = 2.0
                print(">>> CORE MOMENTUM SHORT TRIGGERED (2% RISK)")
            
            # Fallback to Swing Alpha (1% Risk)
            elif (sm1_up >= 0.33) and (m3_success >= 0.28) and not blocked_long and discount_long:
                trade_direction = "BUY"
                risk_percent = 1.0
                print(">>> SWING ALPHA LONG TRIGGERED (1% RISK)")
            elif (sm1_dn >= 0.33) and (m3_success >= 0.28) and not blocked_short and discount_short:
                trade_direction = "SELL"
                risk_percent = 1.0
                print(">>> SWING ALPHA SHORT TRIGGERED (1% RISK)")
                
            # --- EXECUTE ---
            if trade_direction:
                sl_dist = atr * sl_mult
                tp_dist = atr * tp_mult
                
                # Assume standard lot sizing function here based on risk_percent
                # For simulation, volume = risk_percent
                volume = risk_percent 
                
                if trade_direction == "BUY":
                    execute_mt5_trade(symbol, "BUY", tick.ask, tick.ask - sl_dist, tick.ask + tp_dist, volume)
                else:
                    execute_mt5_trade(symbol, "SELL", tick.bid, tick.bid + sl_dist, tick.bid - tp_dist, volume)
                    
                # Sleep to prevent double entry
                time.sleep(900)
            
            time.sleep(60)"""

content_split3 = content.split("            tick = mt5.symbol_info_tick(symbol)")
content_split4 = content_split3[1].split("except Exception as e:")

content = content_split3[0] + logic_patch + "\n        except Exception as e:" + content_split4[1]

with open('trading/execution_loop.py', 'w', encoding='utf-8') as f:
    f.write(content)
