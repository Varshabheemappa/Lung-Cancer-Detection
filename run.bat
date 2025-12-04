@echo off
echo Starting AI Lung Cancer Detection System...
echo.
echo This may take a moment to load the AI model...
echo.
echo Once ready, open your browser and go to: http://127.0.0.1:7860
echo.
echo Press Ctrl+C to stop the server
echo.

cd /d "%~dp0"
.\.venv\Scripts\python.exe app.py

pause


