@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python launcher "py" was not found. Install Python 3.10 or newer and enable Add Python to PATH.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -m venv .venv
)

echo Installing or checking required packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error

echo.
echo Running toxic chat detection...
".venv\Scripts\python.exe" src\toxic_chat_detection.py
if errorlevel 1 goto error

echo.
echo Finished. Check the results folder.
pause
exit /b 0

:error
echo.
echo Something went wrong. Read the error message above.
pause
exit /b 1
