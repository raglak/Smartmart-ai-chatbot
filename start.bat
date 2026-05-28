@echo off
echo.
echo ============================================
echo     SmartMart AI - Quick Start
echo ============================================
echo.

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    echo Virtual environment created.
    echo.
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Install dependencies if needed
echo Checking dependencies...
pip install -r requirements.txt -q

echo.
echo ============================================
echo     Launching SmartMart AI...
echo ============================================
echo.
echo Visit: http://localhost:8501
echo Press Ctrl+C to stop the server
echo.

streamlit run app.py
