import os
import sys

# Ensure project root is on sys.path regardless of cwd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend import database
from backend.api.routes import router
from backend.core.state_manager import StateManager

app = FastAPI(title="FactoryMind Full-Stack API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    database.init_db()
    app.state.state_manager = StateManager()
    print("🤖 FactoryMind Simulation & SQLite DB booted up and ready!")


app.include_router(router)

# Serve the built React app (frontend/dist) when available
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FRONTEND_DIST = os.path.join(PROJECT_ROOT, "frontend", "dist")
if os.path.isdir(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
