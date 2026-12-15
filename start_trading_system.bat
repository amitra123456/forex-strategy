@echo off
title ANT_FOREX Autonomous Trading System Launcher
cd /d "c:\Users\amitr\OneDrive\Documents\ANT_FOREX"
echo ==============================================================================
echo [ANT_FOREX] Starting All Production Trading Services...
echo ==============================================================================
python scripts/start_all_services.py
echo.
echo ==============================================================================
echo [ANT_FOREX] All systems launched. You can close this window.
echo ==============================================================================
pause
