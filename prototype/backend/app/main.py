"""Prototype backend (proposal §3.4.1). Run from the repo root:

    PYTHONPATH=src:prototype/backend uvicorn app.main:app --port 8000
"""
from fastapi import FastAPI

from app.routers import jobs, uploads

app = FastAPI(title="tatrack prototype")
app.include_router(uploads.router)
app.include_router(jobs.router)


@app.get("/api/health")
def health():
    return {"ok": True}
