@echo off
title AI Road Surface Damage Analysis System
echo ============================================================
echo   AI-Based Road Surface Damage Analysis ^& Monitoring System
echo ============================================================
echo.

if not exist "backend\.venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at backend\.venv
    echo Run: python -m venv backend\.venv ^&^& backend\.venv\Scripts\pip install -r backend\requirements.txt
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [INFO] Installing frontend dependencies...
    pushd frontend
    call npm install
    popd
)

echo [1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "RoadSight Backend API" cmd /k "cd /d "%~dp0backend" && .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

timeout /t 3 /nobreak >nul

echo [2/2] Starting Vite Frontend on http://localhost:5173 ...
start "RoadSight Frontend UI" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo Both services are launching in separate terminal windows:
echo   - Frontend Dashboard: http://localhost:5173
echo   - Backend API Docs:   http://127.0.0.1:8000/docs
echo.
pause
