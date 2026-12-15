@echo off
cd /d "c:\Users\amitr\OneDrive\Documents\ANT_FOREX"
echo [%date% %time%] Fetching latest Federal Reserve and Global Macro Data... >> macro_update.log
python download_xauusd_macro.py >> macro_update.log 2>&1
echo [%date% %time%] Update Complete. >> macro_update.log
