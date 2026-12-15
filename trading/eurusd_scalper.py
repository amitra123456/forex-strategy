import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import numpy as np
import MetaTrader5 as mt5
import xgboost as xgb
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from trading.mt5_feed import initialize_mt5

# Configuration
SYMBOL = 'EURUSD'
TP_PIPS = 3.0
SL_PIPS = 8.0  # Champion geometry: Tightened to 8.0p (+250.1p net yield, 3.85 PF)
RISK_PERCENT = 0.001  # 0.1% Risk per trade
MAX_SPREAD_PIPS = 0.8
POLL_SEC = 5
XGB_THRESHOLD = 0.58
REQUIRE_CANDLE_TURN_CONFIRMATION = True  # Enforce Close > Open for BUY, Close < Open for SELL
MIN_TURN_BODY_PIPS = 0.4  # Minimum turn candle body to eliminate doji traps (76.9% WR, 3.75 PF)

last_processed_candle = None

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

def calculate_lot_size(sl_pips):
    account_info = mt5.account_info()
    if account_info is None:
        return 0.0
        
    balance = account_info.balance
    risk_amount = balance * RISK_PERCENT
    
    raw_lots = risk_amount / (sl_pips * 10)
    lots = np.floor(raw_lots * 100) / 100
    
    if lots < 0.01:
        lots = 0.01
        
    return lots

def execute_trade(action, price, sl, tp, comment="XGBScalp"):
    lots = calculate_lot_size(SL_PIPS)
    
    log(f"Executing LIVE {action} at {price:.5f} | SL: {sl:.5f} | TP: {tp:.5f} | Lots: {lots:.2f} (0.1% Risk)")
    
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": lots,
        "type": action,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 10,
        "magic": 999111,
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,  # Fixed to Fill-Or-Kill (broker requirement)
    }
    
    result = mt5.order_send(request)
    if result is None:
        log(f"Order failed! result is None. Error: {mt5.last_error()}")
        return None
        
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        log(f"Order failed! Retcode: {result.retcode}")
    else:
        log(f"Order SUCCESS! Ticket: {result.order}")
        
    return result

def extract_features(df, pos_type):
    ma = df['close'].rolling(20).mean().iloc[-1]
    std = df['close'].rolling(20).std().iloc[-1]
    upper = ma + (2.0 * std)
    lower = ma - (2.0 * std)
    bb_width = (upper - lower) * 10000
    dist_to_ma = (df['close'].iloc[-1] - ma) * 10000
    
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1] * 10000
    
    c_open = df['open'].iloc[-1]
    c_close = df['close'].iloc[-1]
    c_high = df['high'].iloc[-1]
    c_low = df['low'].iloc[-1]
    
    body_size = np.abs(c_close - c_open) * 10000
    
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean().iloc[-1]
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean().iloc[-1]
    rs = gain / loss if loss != 0 else 0
    rsi = 100 - (100 / (1 + rs)) if loss != 0 else 100
    
    hour = df['time'].dt.hour.iloc[-1]
    
    features = pd.DataFrame([{
        'pos_type': pos_type,
        'bb_width': bb_width,
        'dist_to_ma': dist_to_ma,
        'atr': atr,
        'body_size': body_size,
        'rsi': rsi,
        'hour': hour
    }])
    return features, bb_width, atr, body_size

def run_scalper():
    global last_processed_candle
    
    if not initialize_mt5():
        log("MT5 init failed.")
        return
        
    model_path = PROJECT_ROOT / 'models' / 'research' / 'scalper_xgb_final.pkl'
    if not model_path.exists():
        log(f"Model not found at {model_path}. Exiting.")
        return
        
    xgb_model = joblib.load(model_path)
    log(f"Started EURUSD M1 Asian Scalper (LIVE MODE - {RISK_PERCENT*100}% Risk). TP={TP_PIPS}, SL={SL_PIPS}, MinTurnBody={MIN_TURN_BODY_PIPS}p")
    
    while True:
        try:
            positions = mt5.positions_get(symbol=SYMBOL)
            if positions and any(p.magic == 999111 for p in positions):
                time.sleep(POLL_SEC)
                continue
                
            now_utc = datetime.now(timezone.utc)
            hour = now_utc.hour
            
            # Global Sunday Reopen Blackout (No trading on Sunday before Monday 00:00 UTC Tokyo Open)
            if now_utc.weekday() == 6:
                time.sleep(POLL_SEC)
                continue

            if hour == 21 or (hour >= 5 and hour < 22):
                time.sleep(POLL_SEC)
                continue
                
            info = mt5.symbol_info(SYMBOL)
            if info is None: continue
            
            spread = (info.ask - info.bid) * 10000
            if spread > MAX_SPREAD_PIPS:
                time.sleep(POLL_SEC)
                continue
                
            rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 25)
            if rates is None or len(rates) < 25:
                time.sleep(POLL_SEC)
                continue
                
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            
            current_candle_time = df['time'].iloc[-2]
            if last_processed_candle == current_candle_time:
                time.sleep(POLL_SEC)
                continue
            
            ma = df['close'].rolling(20).mean()
            std = df['close'].rolling(20).std()
            upper = ma + (2.0 * std)
            lower = ma - (2.0 * std)
            
            last = df.iloc[-2] # Wait for candle to close
            
            signal = 0
            body_pips = abs(last['close'] - last['open']) * 10000.0
            
            if last['low'] < lower.iloc[-2] and last['close'] > lower.iloc[-2]:
                if not REQUIRE_CANDLE_TURN_CONFIRMATION or (last['close'] > last['open'] and body_pips >= MIN_TURN_BODY_PIPS):
                    signal = 1
                else:
                    if last['close'] <= last['open']:
                        log(f"Veto: Counter-candle BUY pierce rejected (Red candle: Close {last['close']:.5f} <= Open {last['open']:.5f}). Awaiting Green turn candle.")
                    else:
                        log(f"Veto: Micro-doji BUY pierce rejected (Body {body_pips:.2f}p < {MIN_TURN_BODY_PIPS}p). Awaiting decisive Green turn candle.")
            elif last['high'] > upper.iloc[-2] and last['close'] < upper.iloc[-2]:
                if not REQUIRE_CANDLE_TURN_CONFIRMATION or (last['close'] < last['open'] and body_pips >= MIN_TURN_BODY_PIPS):
                    signal = -1
                else:
                    if last['close'] >= last['open']:
                        log(f"Veto: Counter-candle SELL pierce rejected (Green candle: Close {last['close']:.5f} >= Open {last['open']:.5f}). Awaiting Red turn candle.")
                    else:
                        log(f"Veto: Micro-doji SELL pierce rejected (Body {body_pips:.2f}p < {MIN_TURN_BODY_PIPS}p). Awaiting decisive Red turn candle.")
                
            if signal != 0:
                last_processed_candle = current_candle_time # Mark as processed
                features_df, bb_width, atr, body_size = extract_features(df.iloc[:-1], signal)
                
                if body_size < 0.3:
                    log(f"Veto: Doji pierce detected (Body size {body_size:.2f} < 0.3 pips).")
                    time.sleep(POLL_SEC)
                    continue
                    
                if bb_width > 3.8 and atr < 0.75:
                    log(f"Veto: Artificial band width (Width {bb_width:.2f} > 3.8, ATR {atr:.2f} < 0.75).")
                    time.sleep(POLL_SEC)
                    continue
                
                prob_success = xgb_model.predict_proba(features_df)[0][1]
                log(f"Signal Detected (Dir: {signal}). XGBoost Win Prob: {prob_success:.1%}")
                
                if prob_success >= XGB_THRESHOLD:
                    if signal == 1:
                        ask = info.ask
                        sl = ask - (SL_PIPS / 10000.0)
                        tp = ask + (TP_PIPS / 10000.0)
                        execute_trade(mt5.ORDER_TYPE_BUY, ask, sl, tp)
                    elif signal == -1:
                        bid = info.bid
                        sl = bid + (SL_PIPS / 10000.0)
                        tp = bid - (TP_PIPS / 10000.0)
                        execute_trade(mt5.ORDER_TYPE_SELL, bid, sl, tp)
                else:
                    log(f"XGBoost Veto: Trade probability {prob_success:.1%} < {XGB_THRESHOLD:.1%} threshold.")
                    
        except Exception as e:
            log(f"Error: {e}")
            
        time.sleep(POLL_SEC)

if __name__ == '__main__':
    run_scalper()
