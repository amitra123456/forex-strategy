with open('app_dual_engine.py', 'r') as f:
    content = f.read()

old_logic = '''        pos = pos_map.get(asset)
        if pos:
            side = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
            pnl = pos.profit
            vol = pos.volume
            status_str = f"ACTIVE {side} ({vol} Lots)"
        else:
            pnl = 0.0
            status_str = "IDLE (Watching)"
            
        telemetry.append({
            "Asset": asset,
            "Live Price": current_price,
            "Engine Status": status_str,
            "Floating PnL": f"${pnl:.2f}"
        })'''

new_logic = '''        pos = pos_map.get(asset)
        if pos:
            side = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
            pnl = pos.profit
            vol = pos.volume
            pos_str = f"ACTIVE {side} ({vol} Lots)"
        else:
            pnl = 0.0
            pos_str = "NO POSITION"
            
        # Read Live Bot Telemetry JSON
        m1_sig = "-"
        sm1_sig = "-"
        m3_gate = "-"
        state = "OFFLINE"
        try:
            with open(f"trading/telemetry_{asset}.json", "r") as tf:
                tdata = json.load(tf)
                m1_sig = f"{tdata['M1_Dir']} {tdata['M1_Signal']:.2f}"
                sm1_sig = f"{tdata['SM1_Dir']} {tdata['SM1_Signal']:.2f}" if type(tdata['SM1_Signal']) == float else tdata['SM1_Signal']
                m3_gate = f"{tdata['M3_Gate']:.2f}"
                state = tdata['Bot_State']
        except:
            pass
            
        telemetry.append({
            "Asset": asset,
            "Live Price": current_price,
            "M1 Core": m1_sig,
            "SM1 Swing": sm1_sig,
            "M3 Gate": m3_gate,
            "AI Decision": state,
            "Execution": pos_str,
            "Floating PnL": f"${pnl:.2f}"
        })'''

content = content.replace(old_logic, new_logic)

with open('app_dual_engine.py', 'w') as f:
    f.write(content)
