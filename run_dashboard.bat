@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
echo [1/1] Fetching data and generating signal dashboard...
if "%~1"=="" (
    py -X utf8 signal_dashboard.py --refresh
) else (
    py -X utf8 signal_dashboard.py %*
)
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to generate dashboard. Check the message above.
    pause
    exit /b 1
)
