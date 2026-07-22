@echo off
title AthleteIQ AI - IBM watsonx.ai
color 0B
cls
echo.
echo  ============================================================
echo   AthleteIQ AI - Intelligent Athlete Performance Assistant
echo   Powered by IBM watsonx.ai Granite 4
echo  ============================================================
echo.
echo  Starting Flask server...
echo  Browser will open automatically.
echo  If it doesn't open, go to: http://127.0.0.1:5001
echo.
echo  Press Ctrl+C in this window to stop the server.
echo  ============================================================
echo.

cd /d "%~dp0"
"C:\Users\praty\AppData\Local\Python\bin\python.exe" app.py

echo.
echo  Server stopped.
pause
