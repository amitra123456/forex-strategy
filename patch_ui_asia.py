with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find the NY chop mask logic and add Asian chop mask
old_mask = "ny_chop_mask = (p_df['session'] == 'NY_Overlap') & (p_df['london_break_state'] == 0)"
new_mask = """ny_chop_mask = (p_df['session'] == 'NY_Overlap') & (p_df['london_break_state'] == 0)
        asia_chop_mask = (p_df['session'] == 'Asia') & (p_df['london_break_state'] == 0)"""
content = content.replace(old_mask, new_mask)

old_valid_longs = "valid_longs = valid_longs & ~ny_chop_mask & ~compressed_mask & ~long_fvg_miss"
new_valid_longs = "valid_longs = valid_longs & ~ny_chop_mask & ~asia_chop_mask & ~compressed_mask & ~long_fvg_miss"
content = content.replace(old_valid_longs, new_valid_longs)

old_valid_shorts = "valid_shorts = valid_shorts & ~ny_chop_mask & ~compressed_mask & ~short_fvg_miss"
new_valid_shorts = "valid_shorts = valid_shorts & ~ny_chop_mask & ~asia_chop_mask & ~compressed_mask & ~short_fvg_miss"
content = content.replace(old_valid_shorts, new_valid_shorts)

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(content)
