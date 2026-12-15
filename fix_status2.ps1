$status_content = Get-Content -Path "trading/status.py" -Raw
$status_content = $status_content -replace 'if file_age > 120:', "if file_age > 120:
                from trading.telemetry_writer import generate_pair_telemetry_snapshot"
Set-Content -Path "trading/status.py" -Value $status_content
