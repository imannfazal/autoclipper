@echo off
REM run.bat - Windows launcher: creates a virtual environment on first run, installs packages, starts Auto Clipper
cd /d "%~dp0"
if not exist venv (
  echo First run: setting things up. This takes a few minutes...
  python -m venv venv
  call venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call venv\Scripts\activate.bat
)
start "" http://127.0.0.1:8000
python app.py
pause
