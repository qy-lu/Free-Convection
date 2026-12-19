@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 -m candle %*
) else (
    python -X utf8 -m candle %*
)
if errorlevel 1 (
    echo.
    echo CandleFlow could not finish. See the message above and README.md.
    pause
    exit /b 1
)
