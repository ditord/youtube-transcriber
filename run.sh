#!/bin/bash
# Start YouTube Transcriber. Creates a local virtual environment (.venv) on first run.
set -e
cd "$(dirname "$0")"

PY=/opt/homebrew/opt/python@3.11/bin/python3.11
[ -x "$PY" ] || PY=python3

if [ ! -x .venv/bin/python ]; then
    echo "First run: creating .venv and installing requirements (a few minutes)..."
    "$PY" -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
fi

echo "Starting YouTube Transcriber..."
echo "Open http://127.0.0.1:5000 in your browser"
echo "Press Ctrl+C to stop"
echo ""
exec .venv/bin/python app.py
