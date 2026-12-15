with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

old_fvg_miss = "short_fvg_miss = (p_df['london_break_state'] == 0) & (p_df['fvg_dn'] != 1)"
new_fvg_miss = """short_fvg_miss = (p_df['london_break_state'] == 0) & (p_df['fvg_dn'] != 1)
        
        # Overextension Block (Block late-stage exhausted breakouts)
        long_overextended = (p_df['dist_ema_200'] > 3.0) | (p_df['rsi_14'] > 70)
        short_overextended = (p_df['dist_ema_200'] < -3.0) | (p_df['rsi_14'] < 30)"""
content = content.replace(old_fvg_miss, new_fvg_miss)

old_valid_longs = "valid_longs = valid_longs & ~ny_chop_mask & ~asia_chop_mask & ~compressed_mask & ~long_fvg_miss"
new_valid_longs = "valid_longs = valid_longs & ~ny_chop_mask & ~asia_chop_mask & ~compressed_mask & ~long_fvg_miss & ~long_overextended"
content = content.replace(old_valid_longs, new_valid_longs)

old_valid_shorts = "valid_shorts = valid_shorts & ~ny_chop_mask & ~asia_chop_mask & ~compressed_mask & ~short_fvg_miss"
new_valid_shorts = "valid_shorts = valid_shorts & ~ny_chop_mask & ~asia_chop_mask & ~compressed_mask & ~short_fvg_miss & ~short_overextended"
content = content.replace(old_valid_shorts, new_valid_shorts)

# Add cache buster ttl=2 to force reload
content = content.replace("@st.cache_data(show_spinner=False, ttl=1)", "@st.cache_data(show_spinner=False, ttl=2)")

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(content)
