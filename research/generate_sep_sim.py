from pathlib import Path

src_file = Path("research/simulate_last_week_all_pairs.py")
dst_file = Path("research/simulate_september_2026_all_pairs.py")

with open(src_file, "r", encoding="utf-8") as f:
    content = f.read()

# Replace time windows
content = content.replace('START_WEEK = pd.Timestamp("2026-09-28 00:00:00", tz="UTC")', 'START_WEEK = pd.Timestamp("2026-09-01 00:00:00", tz="UTC")')
content = content.replace('END_WEEK = pd.Timestamp("2026-10-02 23:59:59", tz="UTC")', 'END_WEEK = pd.Timestamp("2026-09-30 23:59:59", tz="UTC")')
content = content.replace('WARMUP_START = pd.Timestamp("2026-09-15 00:00:00", tz="UTC")', 'WARMUP_START = pd.Timestamp("2026-08-15 00:00:00", tz="UTC")')

# Replace file paths and titles
content = content.replace('last_week_all_pairs_simulation_trades.csv', 'september_2026_all_pairs_simulation_trades.csv')
content = content.replace('last_week_all_pairs_simulation_summary.json', 'september_2026_all_pairs_simulation_summary.json')
content = content.replace('MASTER 8-PAIR WEEKLY AUDIT SIMULATOR (ANT_FOREX)', 'MASTER 8-PAIR MONTHLY AUDIT SIMULATOR (ANT_FOREX) - SEPTEMBER 2026')
content = content.replace('Monday, September 28, 2026 00:00:00 UTC', 'Tuesday, September 01, 2026 00:00:00 UTC')
content = content.replace('Friday, October 02, 2026 23:45:00 UTC (Market Close)', 'Wednesday, September 30, 2026 23:45:00 UTC (Month Close)')
content = content.replace('THE ENTIRE LAST WEEK', 'THE ENTIRE MONTH OF SEPTEMBER 2026')
content = content.replace('Monday 2026-09-28 00:00 UTC to Friday 2026-10-02 23:45 UTC', 'Tuesday 2026-09-01 00:00 UTC to Wednesday 2026-09-30 23:45 UTC')

with open(dst_file, "w", encoding="utf-8") as f:
    f.write(content)

print(f"Generated {dst_file} successfully ({len(content)} bytes)!")
