import sys
import os

# Hey there! Before we do anything else, we need to make sure Python 
# knows where to find all our cool custom code.
# This adds the parent directory (the project root) to our path so that
# imports like 'from backend.core...' work perfectly without complaining.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Let's bring in the API routes we just built and our mighty StateManager.
from backend.api.routes import router
from backend.core.state_manager import StateManager

# This is the main entry point for our FastAPI application.
# Think of this as the welcoming front door to our entire backend server.
app = FastAPI(title="FactoryMind Backend")

# Our frontend is probably running on a different port (like localhost:3000).
# Browsers are notoriously strict about cross-origin requests, so they'll block it 
# unless we explicitly say it's okay. 
# We're setting up CORS (Cross-Origin Resource Sharing) to allow all origins for now,
# which makes development super smooth and headache-free!
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # We're welcoming everyone during development
    allow_credentials=True,
    allow_methods=["*"],  # Go ahead, use GET, POST, DELETE, whatever you need!
    allow_headers=["*"],  # Accept all headers
)

# This is a special hook that FastAPI runs the moment the server wakes up.
# We use this time to set up our factory floor before any requests come in.
@app.on_event("startup")
def startup_event():
    # We create a single, solitary instance of our StateManager.
    # We definitely don't want multiple simulations running at once and getting confused!
    state_manager = StateManager()
    
    # We safely tuck it away into app.state.
    # app.state is FastAPI's built-in global locker, allowing all our different
    # API routes to access the exact same StateManager instance.
    app.state.state_manager = state_manager
    print("🤖 FactoryMind Simulation is booted up and ready to go!")

from fastapi.staticfiles import StaticFiles

# Finally, we attach all the endpoints we defined over in routes.py
# to our main app. It's like plugging in an extension cord!
app.include_router(router)

# IMPORTANT: We want FastAPI to serve our vanilla HTML/JS frontend!
# We mount this AFTER the API router so our API routes get priority.
# We use an absolute path so this works no matter where you run uvicorn from.
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frontend')
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

