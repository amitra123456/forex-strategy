$status_content = Get-Content -Path "trading/status.py" -Raw
$status_content = $status_content -replace 'if t_path.exists\(\):', "if t_path.exists():
            file_age = time.time() - t_path.stat().st_mtime
            if file_age > 120:
                data = generate_pair_telemetry_snapshot(sym)"
Set-Content -Path "trading/status.py" -Value $status_content
