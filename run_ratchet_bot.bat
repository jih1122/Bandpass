@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ratchet_bot\scripts\run_ratchet_bot.ps1" %*
echo.
pause
