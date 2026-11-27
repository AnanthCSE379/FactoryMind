# FactoryMind

FactoryMind is a **full-stack factory scheduling simulator and Explainable AI (XAI) decision-support platform** built with **React**, **FastAPI**, **SQLite**, and a **MaskablePPO Reinforcement Learning** engine.

Operators can step through complex scheduling environments, compare RL vs. Greedy vs. Heuristic decisions side-by-side, apply Human-in-the-Loop (HITL) overrides, request local LLM explanations, and **save, load, resume, and inspect simulation runs** persisted in SQLite.

## Full-Stack Architecture

- **Frontend (`frontend/`)**: React + Vite Single-Page Application with modular dashboard views (`WorkersGrid`, `TasksGrid`, `XaiSidebar`, `SimulationsModal`) and Vite dev proxy to the backend API.
- **Backend (`backend/`)**: FastAPI REST API with Pydantic request/response schemas serving both live simulation control (`/api/state`, `/api/compute`, `/api/apply`, `/api/explain`, `/api/reset`) and simulation persistence CRUD (`/api/simulations`).
- **Database (`backend/database.py`)**: SQLite relational database with foreign-key cascading across two tables:
  - `simulations`: stores simulation metadata, cumulative reward, HITL override counts, and full serialized environment snapshots for exact pause/resume across server restarts.
  - `step_logs`: stores step-by-step audit trails of every applied action, decision source (`model` / `greedy` / `heuristic` / `custom`), and reward.
- **AI / XAI Engine (`backend/core/`)**: Custom Gymnasium environment (10 workers, 20 tasks, 171-feature state vector, `Discrete(220)` action space with action masking), MaskablePPO `[512, 512, 512]` MLP policy, strategy benchmarking, and local Ollama (`llama3.2:1b`) plain-English explanations.

## How to Run

### Prerequisites
- Python 3.10+
- Node.js 18+ & npm
- Ollama *(optional, for local LLM explanations)*

### 1. Backend Setup
```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend Setup
**Development mode (hot reload on `http://localhost:5173`):**
```bash
cd frontend
npm install
npm run dev
```

**Production build (served directly by FastAPI on `http://localhost:8000`):**
```bash
cd frontend
npm install
npm run build
```

### 3. Optional: Local LLM Explanations
```bash
ollama serve
ollama pull llama3.2:1b
```

## REST API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/state` | Fetch current factory floor state & active simulation metadata |
| `POST` | `/api/compute` | Compare Model, Greedy, and Heuristic recommendations |
| `POST` | `/api/apply` | Apply chosen action (AI or HITL custom override) and advance step |
| `POST` | `/api/explain` | Generate plain-English explanation via Ollama |
| `POST` | `/api/reset` | Reset environment to a new random scenario |
| `GET` | `/api/simulations` | List all saved simulations from SQLite |
| `POST` | `/api/simulations` | Save or update current simulation snapshot & step logs |
| `POST` | `/api/simulations/{id}/load` | Restore a saved simulation snapshot into the live simulator |
| `GET` | `/api/simulations/{id}/logs` | Retrieve step-by-step decision history for a simulation |
| `DELETE` | `/api/simulations/{id}` | Delete a saved simulation and its cascaded step logs |
