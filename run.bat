@echo off
cd /d "%~dp0"

if not exist ".venv" (
    echo Setting up Python virtual environment...
    python -m venv .venv
    .venv\Scripts\pip install --upgrade pip
    .venv\Scripts\pip install -r requirements.txt
)

echo Launching HUZZ HUZZ HUZZ! Hand-Gesture Tracker...
.venv\Scripts\python huzz_tracker.py
pause
