#!/usr/bin/env bash
# Start the prototype backend from the repo root (port 8000; the Vite dev server proxies /api).
cd "$(dirname "$0")/.." && PYTHONPATH=src:prototype/backend exec uvicorn app.main:app --port 8000 "$@"
