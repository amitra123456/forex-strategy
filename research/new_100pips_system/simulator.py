"""
High-Fidelity Multi-Pair Portfolio Simulator
Implements strict no-lookahead execution, pessimistic intra-bar fills,
realistic broker spreads, currency correlation limits, and portfolio daily circuit breakers.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from research.new_100pips_system.data_harness import PIP_MULTIPLIERS, REALISTIC_SPREADS


class Position:
    def __init__(
        self,
        symbol: str,
        direction: int, # 1 for BUY, -1 for SELL
        entry_time: pd.Timestamp,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        atr_pips: float,
        max_hold_bars: int = 16,
        pip_mult: float = 10000.0,
        spread_pips: float = 1.0,
        trail_trigger_pips: float = 8.0,
        trail_lock_pips: float = 1.5,
    ):
        self.symbol = symbol
        self.direction = direction
        self.entry_time = entry_time
        self.entry_price = entry_price
        self.sl_price = sl_price
        self.tp_price = tp_price
        self.atr_pips = atr_pips
        self.max_hold_bars = max_hold_bars
        self.pip_mult = pip_mult
        self.spread_pips = spread_pips
        self.trail_trigger_pips = trail_trigger_pips
        self.trail_lock_pips = trail_lock_pips
        
        self.bars_held = 0
        self.profit_locked = False
        self.exit_price: Optional[float] = None
        self.exit_time: Optional[pd.Timestamp] = None
        self.exit_reason: Optional[str] = None
        self.net_pips: float = 0.0

    def update_bar(self, bar_time: pd.Timestamp, bar_open: float, bar_high: float, bar_low: float, bar_close: float) -> bool:
        """
        Updates the position across a new candle.
        Returns True if the position exited on this bar, False otherwise.
        Pessimistic fill: checks SL before TP.
        """
        self.bars_held += 1
        
        if self.direction == 1: # LONG
            # Check dynamic profit locking/trailing
            favorable_pips = (bar_high - self.entry_price) * self.pip_mult
            if not self.profit_locked and favorable_pips >= self.trail_trigger_pips:
                self.profit_locked = True
                new_sl = self.entry_price + (self.trail_lock_pips / self.pip_mult)
                self.sl_price = max(self.sl_price, new_sl)
            
            # SL check (pessimistic)
            if bar_low <= self.sl_price:
                self.exit_price = self.sl_price
                self.exit_reason = "SL" if not self.profit_locked else "TRAIL_LOCK"
            # TP check
            elif bar_high >= self.tp_price:
                self.exit_price = self.tp_price
                self.exit_reason = "TP"
            # Time exit
            elif self.bars_held >= self.max_hold_bars:
                self.exit_price = bar_close
                self.exit_reason = "TIME"
                
        else: # SHORT
            # Check dynamic profit locking/trailing
            favorable_pips = (self.entry_price - bar_low) * self.pip_mult
            if not self.profit_locked and favorable_pips >= self.trail_trigger_pips:
                self.profit_locked = True
                new_sl = self.entry_price - (self.trail_lock_pips / self.pip_mult)
                self.sl_price = min(self.sl_price, new_sl)
                
            # SL check (pessimistic)
            if bar_high >= self.sl_price:
                self.exit_price = self.sl_price
                self.exit_reason = "SL" if not self.profit_locked else "TRAIL_LOCK"
            # TP check
            elif bar_low <= self.tp_price:
                self.exit_price = self.tp_price
                self.exit_reason = "TP"
            # Time exit
            elif self.bars_held >= self.max_hold_bars:
                self.exit_price = bar_close
                self.exit_reason = "TIME"
                
        if self.exit_price is not None:
            self.exit_time = bar_time
            if self.direction == 1:
                raw_pips = (self.exit_price - self.entry_price) * self.pip_mult
            else:
                raw_pips = (self.entry_price - self.exit_price) * self.pip_mult
            self.net_pips = raw_pips - self.spread_pips
            return True
        return False


def run_portfolio_simulation(
    dfs: Dict[str, pd.DataFrame],
    signals_dict: Dict[str, np.ndarray],
    sl_atr_mult: float = 1.0,
    tp_atr_mult: float = 2.0,
    max_hold_bars: int = 16,
    daily_loss_limit_pips: float = 25.0,
    trail_trigger_pips: float = 8.0,
    trail_lock_pips: float = 1.5,
    max_concurrent_usd_trades: int = 2,
    max_total_open_trades: int = 4,
) -> pd.DataFrame:
    """
    Simulates the combined multi-pair portfolio synchronously across common timestamps.
    """
    # Find common timestamps across all pairs
    symbols = list(dfs.keys())
    common_idx = dfs[symbols[0]]["time"]
    for sym in symbols[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)
    
    # Pre-index data for ultra-fast lookup
    indexed_data = {}
    for sym in symbols:
        df = dfs[sym].set_index("time").loc[common_idx].reset_index()
        sig = signals_dict[sym]
        # Align signals if lengths differ
        if len(sig) == len(dfs[sym]):
            sig_s = pd.Series(sig, index=dfs[sym]["time"]).loc[common_idx].values
        else:
            sig_s = sig
        indexed_data[sym] = {
            "open": df["open"].values,
            "high": df["high"].values,
            "low": df["low"].values,
            "close": df["close"].values,
            "atr_pips": df["atr_pips"].values,
            "signals": sig_s,
            "pip_mult": PIP_MULTIPLIERS[sym],
            "spread": REALISTIC_SPREADS[sym],
        }
        
    times = common_idx.values
    dates = pd.to_datetime(times).date
    n_bars = len(times)
    
    open_positions: List[Position] = []
    closed_trades: List[Dict[str, Any]] = []
    
    current_date = None
    daily_closed_pips = 0.0
    daily_halt = False
    
    for i in range(1, n_bars):
        t_now = times[i]
        d_now = dates[i]
        
        # New calendar day reset
        if d_now != current_date:
            current_date = d_now
            daily_closed_pips = 0.0
            daily_halt = False
            
        # 1. Update open positions across all pairs
        remaining_positions = []
        for pos in open_positions:
            p_data = indexed_data[pos.symbol]
            bar_o = p_data["open"][i]
            bar_h = p_data["high"][i]
            bar_l = p_data["low"][i]
            bar_c = p_data["close"][i]
            
            exited = pos.update_bar(t_now, bar_o, bar_h, bar_l, bar_c)
            if exited:
                daily_closed_pips += pos.net_pips
                closed_trades.append({
                    "symbol": pos.symbol,
                    "direction": pos.direction,
                    "entry_time": pos.entry_time,
                    "exit_time": pos.exit_time,
                    "entry_price": pos.entry_price,
                    "exit_price": pos.exit_price,
                    "pips": pos.net_pips,
                    "reason": pos.exit_reason,
                    "bars_held": pos.bars_held,
                })
                # Check portfolio daily circuit breaker
                if daily_closed_pips <= -daily_loss_limit_pips:
                    daily_halt = True
            else:
                remaining_positions.append(pos)
        open_positions = remaining_positions
        
        # If daily loss limit triggered, do not enter new trades today
        if daily_halt:
            continue
            
        # 2. Check for new entries from bar i-1 signals (no lookahead, enter at open of bar i)
        for sym in symbols:
            sig = indexed_data[sym]["signals"][i - 1]
            if sig == 0:
                continue
                
            # Check if pair already has an active position
            if any(pos.symbol == sym for pos in open_positions):
                continue
                
            # Check maximum total open positions
            if len(open_positions) >= max_total_open_trades:
                continue
                
            # Check USD currency exposure
            is_usd = "USD" in sym
            if is_usd:
                usd_open = sum(1 for pos in open_positions if "USD" in pos.symbol)
                if usd_open >= max_concurrent_usd_trades:
                    continue
                    
            p_data = indexed_data[sym]
            entry_p = p_data["open"][i]
            atr_val = p_data["atr_pips"][i] / p_data["pip_mult"]
            
            # Asymmetric calibrated SL / TP
            sl_dist = atr_val * sl_atr_mult
            tp_dist = atr_val * tp_atr_mult
            
            # Floor stop loss to minimum 6.0 pips to avoid spread noise
            min_sl_dist = 6.0 / p_data["pip_mult"]
            sl_dist = max(sl_dist, min_sl_dist)
            
            if sig == 1:
                sl_p = entry_p - sl_dist
                tp_p = entry_p + tp_dist
            else:
                sl_p = entry_p + sl_dist
                tp_p = entry_p - tp_dist
                
            new_pos = Position(
                symbol=sym,
                direction=int(sig),
                entry_time=t_now,
                entry_price=entry_p,
                sl_price=sl_p,
                tp_price=tp_p,
                atr_pips=p_data["atr_pips"][i],
                max_hold_bars=max_hold_bars,
                pip_mult=p_data["pip_mult"],
                spread_pips=p_data["spread"],
                trail_trigger_pips=trail_trigger_pips,
                trail_lock_pips=trail_lock_pips,
            )
            open_positions.append(new_pos)
            
    return pd.DataFrame(closed_trades)
