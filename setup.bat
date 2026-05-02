@echo off
echo ============================================
echo  GTA Vice City AI — Environment Setup
echo ============================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10+ from python.org
    pause
    exit /b 1
)

echo [1/4] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat

echo.
echo [2/4] Upgrading pip...
python -m pip install --upgrade pip --quiet

echo.
echo [3/4] Installing dependencies...
pip install -r requirements.txt

echo.
echo [4/4] Creating __init__.py files...
type nul > memory\__init__.py
type nul > controller\__init__.py
type nul > environment\__init__.py
type nul > agent\__init__.py
type nul > utils\__init__.py

echo.
echo ============================================
echo  Setup complete!
echo ============================================
echo.
echo Next steps:
echo   1. Start GTA Vice City
echo   2. Activate venv:  venv\Scripts\activate
echo   3. Test memory:    python memory\reader.py
echo   4. Test controls:  python controller\input.py
echo   5. Start training: python train.py
echo.
pause
