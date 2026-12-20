#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "/opt/homebrew/opt/python@3.15/bin/python3.15" ]; then
        PYTHON_BIN="/opt/homebrew/opt/python@3.15/bin/python3.15"
    else
        PYTHON_BIN="python3"
    fi
fi

if [ ! -d "env" ]; then
    echo "Creating Python venv in $PWD/env using $PYTHON_BIN ..."
    "$PYTHON_BIN" -m venv env
fi

env/bin/python -m pip install --upgrade pip
env/bin/python -m pip install -r requirements.txt
echo ""
echo "Environment ready: $PWD/env/bin/python"
