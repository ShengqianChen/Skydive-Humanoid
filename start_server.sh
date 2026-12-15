#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python_bin=python3
if [[ -x .venv/bin/python ]]; then
    python_bin=.venv/bin/python
fi
exec "$python_bin" -B -u server.py --host 127.0.0.1 --port 0 --open-browser "$@"
