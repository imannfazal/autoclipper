#!/usr/bin/env bash
# run.sh - Mac/Linux launcher: creates a virtual environment on first run, installs packages, starts Auto Clipper
cd "$(dirname "$0")"
if [ ! -d venv ]; then
  echo "First run: setting things up. This takes a few minutes..."
  python3 -m venv venv
  source venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
else
  source venv/bin/activate
fi
(sleep 2; (open http://127.0.0.1:8000 || xdg-open http://127.0.0.1:8000) >/dev/null 2>&1) &
python app.py
